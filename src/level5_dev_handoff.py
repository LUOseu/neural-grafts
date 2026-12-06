#!/usr/bin/env python3
"""Recompute the two frozen L5 prefix ladders with common unit/entropy fits."""

import argparse
import hashlib
from pathlib import Path
import shutil
import time

import numpy as np

from formal_discovery import atomic_json, digest, read_json
from level5_dense_banks import partition_dense_prefix_banks
from level5_dev import TEMPERATURE, TRAIN_POSITIONS, dev_manifest, runtime
from level5_dev_v2 import require_teacher_gate
from level5_teachers import load_teacher
from math_output_controls import capture_prefix_matrices, read_support, select_prefixes
from output_control_fit import (OutputController, PredictedLogitShift, entropy_position_weights,
                                fit_output_control, matched_scale, prefix_metrics)

ROLES = {'lora': ('level5_dev_v5', 32), 'residual': ('level5_dev_v7', 64)}
BANKS = ('support', 'calibration', 'audit')
ARRAYS = ('hidden', 'base_logits', 'centered_delta', 'qids')


def matrix_digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(8 << 20), b''):
            checksum.update(block)
    return checksum.hexdigest()


def idle_uuid(inventory, computes, preference):
    rows = {}
    busy = {line.strip() for line in computes.splitlines()}
    for line in inventory.splitlines():
        index, uuid, used, activity = (part.strip() for part in line.split(','))
        if uuid.startswith('GPU-') and uuid not in busy and int(used) < 500 and int(activity) == 0:
            rows[int(index)] = uuid
    return [rows[index] for index in preference if index in rows]


def paired_audit(uniform, weighted, *, draws=4000, seed=99128):
    before, after = np.asarray(uniform, dtype=float), np.asarray(weighted, dtype=float)
    if (before.shape != after.shape or before.ndim != 2 or before.shape[1] != 3 or
            not np.array_equal(before[:, 1], after[:, 1]) or before[:, 1].sum() == 0):
        raise ValueError('Paired audit must reuse the same nonempty set of teacher flips')
    kl = after[:, 0] - before[:, 0]
    recovery = after[:, 2] - before[:, 2]
    sample = np.random.default_rng(seed).integers(0, len(kl), size=(draws, len(kl)))
    n_flips = before[sample, 1].sum(axis=1)
    intervals = lambda values: np.quantile(values, [.025, .975]).tolist()
    eligible = n_flips > 0
    return {'deep_to_controller_kl_delta': float(kl.mean()),
            'deep_to_controller_kl_delta_95': intervals(kl[sample].mean(axis=1)),
            'flip_recovery_delta': float(recovery.sum() / before[:, 1].sum()),
            'flip_recovery_delta_95': intervals(recovery[sample][eligible].sum(axis=1) / n_flips[eligible]),
            'teacher_flips': int(before[:, 1].sum()), 'bootstrap_draws': draws}


def archive(args):
    version, density = ROLES[args.role]
    source = args.results / version / args.role
    dev = dev_manifest(args.dev_manifest)
    support = read_json(args.support_manifest)
    if (set(support) != {'support', 'provenance'} or len(support['support']) != 120 or
            support['provenance']['parent_formal_split_sha256'] !=
            dev['provenance']['parent_formal_split_sha256']):
        raise ValueError('Mismatched dev-only and support-only exports')
    subject = source / 'teacher_frozen.npz'
    teacher_audit_path = source / 'teacher_dense_audit.json'
    teacher_audit = read_json(teacher_audit_path)
    require_teacher_gate(teacher_audit['fit_gate'], teacher_audit['audit_gate'])
    if digest(subject) != teacher_audit['teacher_sha256']:
        raise ValueError('Archived teacher does not match its audited checksum')
    shared = source / 'reused_shared'
    summary = read_json(shared / 'summary.json')
    dev_sha = digest(args.dev_manifest)
    if (summary['status'] != 'COMPLETE' or summary['panel'] != 'dev' or
            summary['manifest_sha256'] != dev_sha or summary['slots'] != 4 or
            summary['source_row_ids'] != [row['source_row_id'] for row in dev['dev']] or
            summary['contract_sha256'] != digest(shared / 'contract.json')):
        raise ValueError('Unexpected shared dev receipts')
    questions = [[] for _ in dev['dev']]
    for name, checksum in sorted(summary['receipt_sha256'].items()):
        path = shared / 'receipts' / name
        if digest(path) != checksum:
            raise ValueError(f'Modified shared receipt: {path}')
        for row in read_json(path)['rows']:
            questions[row['q']].append(row)
    fit, audit, design = partition_dense_prefix_banks({'questions': questions}, positions_per_question=density)
    old_design = read_json(source / 'prefix_banks.json')
    for bank in ('calibration', 'audit'):
        if design['banks'][bank]['sha256'] != old_design['banks'][bank]['sha256']:
            raise ValueError(f'{bank} prefix membership changed')
    provenance = {'teacher_sha256': digest(subject), 'teacher_audit_sha256': digest(teacher_audit_path),
                  'shared_dev_sha256': digest(shared / 'summary.json'), 'dev_manifest_sha256': dev_sha,
                  'support_manifest_sha256': digest(args.support_manifest),
                  'locked_test_opened': False, 'design': design,
                  'reference_equal_weight': read_json(source / 'ladder' / 'prefix_results.json')
                  ['controls']['rank8_conditional']['audit_metrics']}
    return subject, dev['dev'], support['support'], fit, audit, provenance


def capture(args):
    subject, dev, support, fit, audit, provenance = archive(args)
    if args.mode == 'preflight':
        print(args.role, provenance['teacher_sha256'], provenance['design']['requested_positions_per_question'])
        return
    out = args.out
    receipt = out / 'capture.json'
    if receipt.is_file():
        if read_json(receipt)['provenance'] != provenance:
            raise ValueError('Capture provenance changed')
        return
    rows, _ = read_support(args.support_run, args.support_manifest)
    train = select_prefixes(rows, max_positions=TRAIN_POSITIONS, seed=12303)
    root = args.matrix_root or out / 'matrices'
    root.mkdir(parents=True, exist_ok=True)
    model_config = read_json(args.model / 'config.json')
    positions = sum(len(offsets) for schedule in (train, fit, audit) for _, _, offsets in schedule)
    needed = positions * (2 * model_config['vocab_size'] + model_config['hidden_size']) * 4
    if shutil.disk_usage(root).free < needed + (1 << 30):
        raise RuntimeError(f'Insufficient scratch space for {needed:,} prefix bytes')
    action, _ = load_teacher(subject)
    start = time.perf_counter()
    engine = runtime(args, dev, support)
    booked = {}
    for name, schedule in zip(BANKS, (train, fit, audit)):
        atomic_json(out / 'progress.json', {'stage': 'CAPTURE', 'bank': name})
        begin = time.perf_counter()
        arrays = capture_prefix_matrices(engine, 'support' if name == 'support' else 'dev',
                                        schedule, action, root, storage_name=name)
        booked[name] = {'wall_s': time.perf_counter() - begin, 'positions': len(arrays['qids']),
                        'bytes': {key: (root / f'{name}_{key}.npy').stat().st_size for key in ARRAYS}}
        del arrays
    atomic_json(receipt, {'status': 'CAPTURED', 'provenance': provenance,
                         'matrices': str(root.resolve()), 'banks': booked,
                         'wall_s': time.perf_counter() - start})


def audit_controller(bank, controller, scale):
    qids = bank['qids']
    changes = np.flatnonzero(qids[1:] != qids[:-1]) + 1
    q_positions = np.split(np.arange(len(qids)), changes)
    if len({int(qids[indices[0]]) for indices in q_positions}) != len(q_positions):
        raise ValueError('Expected contiguous question blocks')
    per_question = []
    for indices in q_positions:
        block = slice(indices[0], indices[-1] + 1)
        metrics = prefix_metrics(bank['base_logits'][block], bank['centered_delta'][block],
                                 PredictedLogitShift(controller, bank['hidden'][block]),
                                 temperature=TEMPERATURE, scale=scale)
        per_question.append(metrics | {'question': int(qids[indices[0]])})
    means = {key: float(np.mean([row[key] for row in per_question])) for key in
             ('base_to_deep_kl', 'base_to_controller_kl', 'deep_to_controller_kl')}
    counts = {key: sum(row[key] for row in per_question) for key in
              ('deep_argmax_flips', 'deep_flips_recovered', 'controller_argmax_flips')}
    teacher, observed = means['base_to_deep_kl'], means['base_to_controller_kl']
    return means | counts | {'deep_flip_recovery_fraction': counts['deep_flips_recovered'] /
        counts['deep_argmax_flips'] if counts['deep_argmax_flips'] else None,
        'audit_strength_matched': bool(teacher > 0 and .75 * teacher <= observed <= 1.25 * teacher),
        'questions': len(per_question), 'per_question': per_question}


def fit(args):
    start = time.perf_counter()
    out = args.out
    receipt = read_json(out / 'capture.json')
    root = Path(receipt['matrices'])
    arrays = {}
    matrix_hashes = {}
    for name in BANKS:
        arrays[name] = {}
        for key in ARRAYS:
            path = root / f'{name}_{key}.npy'
            if path.stat().st_size != receipt['banks'][name]['bytes'][key]:
                raise ValueError(f'Modified prefix matrix: {path}')
            arrays[name][key] = np.load(path, mmap_mode='r', allow_pickle=False)
            matrix_hashes[path.name] = matrix_digest(path)
    train, calibrate, audit = (arrays[name] for name in BANKS)
    relative = entropy_position_weights(train['base_logits'], train['qids'], temperature=TEMPERATURE)
    reports = {}
    rank = 8
    for name, weight in (('uniform', None), ('entropy', relative)):
        atomic_json(out / 'progress.json', {'stage': 'FIT', 'method': name})
        begin = time.perf_counter()
        ctrl = fit_output_control(train['hidden'], train['centered_delta'], train['qids'],
                                  rank=rank, position_weights=weight)
        path = out / f'{name}_rank8.npz'
        ctrl.save(path, provenance=receipt['provenance'], dtype=np.float32)
        ctrl = OutputController.load(path)
        fit_wall = time.perf_counter() - begin
        cal = matched_scale(calibrate['base_logits'], calibrate['centered_delta'],
                            PredictedLogitShift(ctrl, calibrate['hidden']), calibrate['qids'],
                            temperature=TEMPERATURE)
        audit_metrics = audit_controller(audit, ctrl, cal['scale'])
        reports[name] = {'calibration': cal, 'audit': audit_metrics, 'fit_wall_s': fit_wall,
                         'factors_sha256': digest(path), 'factors_bytes_fp32_archive': path.stat().st_size}
    keys = ('deep_to_controller_kl', 'deep_argmax_flips', 'deep_flips_recovered')
    rows = [[tuple(row[key] for key in keys) for row in reports[name]['audit']['per_question']]
            for name in ('uniform', 'entropy')]
    audit_pair = paired_audit(*rows)
    atomic_json(out / 'summary.json', {'status': 'COMPLETE', 'rank': rank, 'provenance': receipt['provenance'],
        'capture_sha256': digest(out / 'capture.json'), 'matrix_sha256': matrix_hashes, 'controls': reports,
        'paired_entropy_minus_uniform': audit_pair,
        'declared_weight': 'base entropy midrank 1-4, temperature .6, equal total mass per support question',
        'both_strength_matched': all(x['calibration']['matched'] and x['audit']['audit_strength_matched']
                                     for x in reports.values()), 'fit_and_audit_cpu_wall_s': time.perf_counter() - start})
    atomic_json(out / 'progress.json', {'stage': 'COMPLETE'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('preflight', 'capture', 'fit'))
    parser.add_argument('--role', choices=ROLES, required=True)
    for name in ('model', 'checkout', 'dev-manifest', 'support-manifest', 'support-run', 'results', 'out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--matrix-root', type=Path)
    args = parser.parse_args()
    (fit if args.mode == 'fit' else capture)(args)


if __name__ == '__main__':
    main()
