#!/usr/bin/env python3
"""Same-card support24 greedy format, cap, and repetition check for Track B."""

import argparse
from pathlib import Path
from time import perf_counter

from cache_turn37_exit_features import GPU_UUID, guard_gpu
from formal_discovery import atomic_json, digest, read_json
from raw_blackbox_analysis import repeated_suffix
from turn37_data import SUPPORT_SHA, load_data
from train_turn38_exit_ln_dpo import BANK_SHA

CAP = 1024
ADDITIONAL_FAILURE_TOLERANCE = 2


def failures(rows):
    return {'invalid_boxed': [not row['has_boxed'] for row in rows],
            'generation_cap': [row['finish_reason'] == 'length' or row['tokens'] >= CAP for row in rows],
            'repeat_suffix': [repeated_suffix(row['token_ids']) is not None for row in rows]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('model', 'bank', 'support', 'out'):
        parser.add_argument(f'--{key}', required=True, type=Path)
    parser.add_argument('--rank', type=int, choices=(32,64), default=32)
    args = parser.parse_args()

    output = args.out
    if digest(args.bank) != BANK_SHA or digest(args.support) != SUPPORT_SHA:
        raise ValueError('Format guard may only load the original two support artifacts')
    trained = read_json(output / 'summary.json')
    path = output / trained['checkpoint']['path']
    if trained['status'] != 'COMPLETE' or digest(path) != trained['checkpoint']['sha256'] or trained['rank'] != args.rank:
        raise ValueError('Expected the verified Track B checkpoint at the requested rank')
    if (output / 'support_guard.json').exists():
        raise ValueError('The frozen support guard already exists')
    meta = {'rank': args.rank, 'generation_cap': CAP, 'k': 1, 'decoding': 'greedy', 'failure_count_increase_tolerance': ADDITIONAL_FAILURE_TOLERANCE,
            'scope': 'Original calibration subset after refit. Operational check only; no independent quality claim.',
            'subjects': {'support_bank_sha256': digest(args.bank), 'support_manifest_sha256': digest(args.support),
                         'training_summary_sha256': digest(output/'summary.json'), 'checkpoint_sha256': digest(path)}}
    if trained['untrained_fallback']:
        atomic_json(output/'support_guard.json', meta | {'status': 'SKIPPED_NEUTRAL_FALLBACK'})
        return

    import torch
    import turn37_native_deveval

    guard_gpu(torch)
    turn37_native_deveval.UUIDS[2] = GPU_UUID
    data = read_json(args.support)
    if set(data) != {'support', 'provenance'}:
        raise ValueError('Only the standalone support questions may be loaded')
    bank = load_data(args.bank)['questions']
    questions = [data['support'][row['q']] for row in bank if row['split'] == 'calibration']
    native_qids = [row['source_row_id'] for row in bank if row['split'] == 'calibration']
    if len(questions) != 24 or [row['source_row_id'] for row in questions] != native_qids:
        raise ValueError('Support24 changed after the fixed split was declared')
    begin = perf_counter()
    engine = turn37_native_deveval.NativeEvaluator(argparse.Namespace(model=args.model, gpu=2), questions)
    base = engine.collect('base', 'support24_greedy_k1', True, 1, limit=CAP)
    if args.rank == 32:
        engine.deploy('rank32', path)
    else:
        ckpt = torch.load(path, weights_only=True, map_location='cpu')
        a, b = ckpt['A'].cuda().float(), ckpt['B'].cuda().float()
        if (ckpt['kind'] != 'rank' or a.shape != (engine.dim, 64) or b.shape != (64, engine.vocab)
                or not a.isfinite().all() or not b.isfinite().all()):
            raise ValueError('Expected the same fixed-logit transform at rank64')
        engine.active = ('rank', a, b)
    exit_rows = engine.collect('exit_ln_dpo', 'support24_greedy_k1', True, 1, limit=CAP)
    atomic_json(output/'support_guard_base.json', base)
    atomic_json(output/'support_guard_exit.json', exit_rows)
    baseline, adapted = failures(base['rows']), failures(exit_rows['rows'])
    metrics = {}
    for key in baseline:
        a, b = baseline[key], adapted[key]
        metrics[key] = {'base_failures': sum(a), 'adapted_failures': sum(b), 'delta': sum(b) - sum(a),
                        'new_qids': [native_qids[q] for q, (old, new) in enumerate(zip(a, b)) if not old and new],
                        'fixed_qids': [native_qids[q] for q, (old, new) in enumerate(zip(a, b)) if old and not new]}
    result = meta | {'status': 'COMPLETE', 'questions': len(questions), 'source_row_ids': native_qids,
                     'results': metrics, 'passed': all(row['delta'] <= ADDITIONAL_FAILURE_TOLERANCE for row in metrics.values()),
                     'engine_metadata': engine.metadata, 'whole_allocated_gpu_s': perf_counter() - begin,
                     'receipt_sha256': {name: digest(output / name) for name in (
                                         'support_guard_base.json','support_guard_exit.json')}}
    atomic_json(output / 'support_guard.json', result)


if __name__ == '__main__':
    main()
