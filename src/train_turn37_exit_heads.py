#!/usr/bin/env python3
"""Train fixed exit adaptation arms on a full-pass 96/24 support protocol."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
from random import Random
from time import perf_counter

from cache_turn37_exit_features import GPU_UUID, VOCAB_CHUNK, audit_offsets, guard_gpu, save_torch
from formal_discovery import atomic_json, digest, read_json
from turn37_data import load_data
from turn37_exit_heads import checkpoint, initialize
from turn37_exit_heads_v2 import StreamedLMHead

ARMS = {'dpo': ('rank', 'dpo', .0005, 0.),
        'entropy_dpo': ('rank', 'entropy_dpo', .0005, 0.),
        'rank0_rft': ('bias', 'rft', .002, .10),
        'exit_rft': ('rank', 'rft', .0005, .10)}
TOKENS_PER_STEP = 8192
BETA = .1
KL_CAP = .05


def training_units(questions, cache, objective):
    records = []
    for q in questions:
        banks = cache[q['q']]
        if objective == 'rft':
            records.extend((banks[row['slot']],) for row in q['tickets'] if row['correct'])
        else:
            records.extend((banks[a], banks[b]) for a, b in q['pairs'])
    for unit in records:
        if any(len(row['target']) != row['total_tokens'] for row in unit):
            raise ValueError('An adaptation trajectory is missing native completion tokens')
    return records


def minibatches(records, seed=None):
    ordering = list(range(len(records)))
    if seed is not None:
        Random(seed).shuffle(ordering)
    selected, tokens = [], 0
    for index in ordering:
        unit = records[index]
        cost = sum(len(row['target']) for row in unit)
        if selected and tokens + cost > TOKENS_PER_STEP:
            yield selected
            selected, tokens = [], 0
        selected.append(unit)
        tokens += cost
    if selected:
        yield selected


def collate(torch, units, mode, device):
    rows = [row for unit in units for row in unit]
    h = torch.cat([r['h'] for r in rows]).to(device=device)
    target = torch.cat([r['target'] for r in rows]).to(device=device)
    logz = torch.cat([r['base_lz'] for r in rows]).to(device=device)
    old_lp = torch.cat([r['base_lp'] for r in rows]).to(device=device)
    if mode == 'rft':
        def objective(ratio):
            return -(old_lp + ratio).mean()

        return h, target, logz, objective, torch.full_like(logz, -1. / len(logz))
    lengths = [len(r['target']) for r in rows]
    row_ids = torch.repeat_interleave(torch.arange(len(rows)), torch.tensor(lengths)).to(device)
    entropy = torch.cat([((1 + r['entropy']) / (1 + r['entropy']).mean()) if mode == 'entropy_dpo'
                         else torch.ones_like(r['entropy']) for r in rows]).to(device=device)

    def pair_margins(ratio):
        sums = torch.zeros(len(rows), dtype=ratio.dtype, device=device).scatter_add_(0, row_ids, ratio * entropy)
        return sums[::2] - sums[1::2]

    def objective(ratio):
        return torch.nn.functional.softplus(-BETA * pair_margins(ratio)).mean()

    def derivative(ratio):
        grad = -BETA * torch.sigmoid(-BETA * pair_margins(ratio)) / len(units)
        return torch.stack((grad, -grad), dim=1).reshape(-1)[row_ids] * entropy

    return h, target, logz, objective, derivative


def train_one_pass(torch, head, params, records, objective, lr, kl_coeff, seed, progress_path):
    optimizer = torch.optim.Adam(params.values(), lr=lr, foreach=False)
    tokens = steps = seen = 0
    torch.cuda.synchronize()
    start = perf_counter()
    log_path = []
    for batch in minibatches(records, seed):
        h, target, logz, loss, coefficients = collate(torch, batch, objective, head.weight.device)
        optimizer.zero_grad()
        with torch.no_grad():
            ratio, kl = head.streamed_gradient(h, target, logz, params, coefficients, kl_coeff)
            torch.nn.utils.clip_grad_norm_(list(params.values()), max_norm=1.)
            optimizer.step()
            value = float(loss(ratio))
            kl_value = float(kl.mean())
            if not torch.isfinite(kl).all() or not torch.isfinite(ratio).all():
                raise ValueError('Nonfinite exit policy statistics during training')
        tokens += len(h)
        steps += 1
        seen += len(batch)
        log_path.append({'step': steps, 'training_objective': value, 'kl_policy_to_base_nats_per_token': kl_value,
                         'seen_units': seen, 'seen_completion_tokens': tokens})
        if steps == 1 or steps % 5 == 0:
            atomic_json(progress_path, log_path[-1] | {'total_units': len(records)})
            print(progress_path.name, steps, seen, '/', len(records), tokens, value, kl_value, flush=True)
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    return {'gpu_wall_s': elapsed, 'gpu_h': elapsed / 3600., 'optimizer_steps': steps,
            'units': seen, 'tokens': tokens, 'train_log': log_path}


def evaluate_objective(torch, head, params, records, objective):
    total = n = 0
    for batch in minibatches(records):
        h, target, logz, loss, _ = collate(torch, batch, objective, head.weight.device)
        ratio, _, _, _ = head.transformed_statistics(h, target, logz, params, head.latent(h, params))
        size = len(h) if objective == 'rft' else len(batch)
        total += float(loss(ratio)) * size
        n += size
    return total / n


def kl_audit(torch, head, params, questions, cache):
    # One frozen lowest-slot completion per calibration question, equal weight
    # per question after averaging the fixed 16 positions within its trajectory.
    evidence = []
    for q in questions:
        slot = min(row['slot'] for row in q['tickets'])
        source = cache[q['q']][slot]
        wanted = audit_offsets(source['total_tokens'])
        available = {p: i for i, p in enumerate(source['positions'])}
        offsets = [available[p] for p in wanted]
        device = head.weight.device
        h, target, logz = (source[key][offsets].to(device) for key in ('h', 'target', 'base_lz'))
        _, kl, _, _ = head.transformed_statistics(h, target, logz, params, head.latent(h, params))
        evidence.append({'q': q['q'], 'source_row_id': q['source_row_id'], 'slot': slot, 'offsets': wanted,
                         'kl_policy_to_base_nats': kl.clamp_min(0.).cpu().tolist()})
    means = [sum(r['kl_policy_to_base_nats']) / len(r['offsets']) for r in evidence]
    return {'per_question_mean_policy_to_base_nats': sum(means) / len(means),
            'max_question_mean_policy_to_base_nats': max(means),
            'audit_plan_sha256': hashlib.sha256(json.dumps([[r['q'],r['slot'],r['offsets']] for r in evidence],
                                                           separators=(',', ':')).encode()).hexdigest(),
            'questions': evidence}


def read_cache(torch, root, corpus, bank_path):
    source = root / 'cache'
    summary = read_json(source / 'summary.json')
    contract = read_json(source / 'contract.json')
    if (summary['status'] != 'COMPLETE' or summary['contract_sha256'] != digest(source / 'contract.json')
            or contract['bank_sha256'] != digest(bank_path) or contract['gpu_uuid'] != GPU_UUID):
        raise ValueError('Frozen feature cache lacks the expected support provenance')
    weights = source / 'lm_head_bf16.pt'
    if digest(weights) != summary['head_sha256']:
        raise ValueError('Frozen exit projection weights changed')
    cache = {}
    for q in corpus['questions']:
        p = source / f'q{q["q"]:04}.pt'
        if digest(p) != summary['receipts'][p.name]['sha256']:
            raise ValueError(f'Frozen input cache receipt changed at {p}')
        row = torch.load(p, map_location='cpu', weights_only=True)
        if (row['q'], row['source_row_id']) != (q['q'], q['source_row_id']):
            raise ValueError('Frozen question IDs diverged')
        cache[q['q']] = row['slots']
    return StreamedLMHead(torch.load(weights, map_location='cuda', weights_only=True), VOCAB_CHUNK), cache


def initial(torch, head, kind):
    return initialize(torch, kind, head.hidden, head.vocab, head.weight.device)


def stage_parameter(torch, params, root, name):
    path = root / 'checkpoints' / f'{name}.pt'
    save_torch(torch, path, checkpoint(params))
    return {'path': str(path.relative_to(root)), 'sha256': digest(path)}


def arm_run(torch, name, questions, head, cache, root):
    whole_arm_start = perf_counter()
    kind, objective, lr, kl_coeff = ARMS[name]
    fit = [q for q in questions if q['split'] == 'fit']
    calibration = [q for q in questions if q['split'] == 'calibration']
    fit_records = training_units(fit, cache, objective)
    calibration_records = training_units(calibration, cache, objective)
    all_records = training_units(questions, cache, objective)
    frozen = initial(torch, head, kind)
    fit_params = initial(torch, head, kind)
    baseline = evaluate_objective(torch, head, frozen, calibration_records, objective)
    fit_cost = train_one_pass(torch, head, fit_params, fit_records, objective, lr, kl_coeff, 37101, root / f'{name}_fit_progress.json')
    fit_audit = kl_audit(torch, head, fit_params, calibration, cache)
    validated = evaluate_objective(torch, head, fit_params, calibration_records, objective)
    chosen = validated < baseline and fit_audit['per_question_mean_policy_to_base_nats'] <= KL_CAP
    atomic_json(root / f'{name}_selection.json', {'fit_arm': name, 'fit_96': fit_cost, 'calibration_baseline': baseline,
         'calibration_trained': validated, 'calibration_kl': fit_audit, 'selected_one_full_pass': chosen})
    final_params = initial(torch, head, kind)
    refit = (train_one_pass(torch, head, final_params, all_records, objective, lr, kl_coeff, 37102, root / f'{name}_refit_progress.json')
             if chosen else {'gpu_wall_s': 0., 'gpu_h': 0., 'optimizer_steps': 0, 'units': 0, 'tokens': 0})
    refit_audit = kl_audit(torch, head, final_params, calibration, cache)
    passed = refit_audit['per_question_mean_policy_to_base_nats'] <= KL_CAP
    exported_kl = refit_audit
    if not passed:
        stage_parameter(torch, final_params, root, name + '_over_kl')
        final_params = frozen
        exported_kl = kl_audit(torch, head, frozen, calibration, cache)
    manifest = stage_parameter(torch, final_params, root, name)
    result = {'status': 'COMPLETE', 'kind': kind, 'objective': objective, 'learning_rate': lr,
              'selection_on_96_train_24_calibration': chosen, 'refit_120': refit,
              'refit_common_kl': refit_audit, 'exported_checkpoint_common_kl': exported_kl,
              'checkpoint': manifest, 'untrained_fallback': not (chosen and passed),
              'allocated_gpu_wall_s': perf_counter() - whole_arm_start,
              'train_kl_coefficient': kl_coeff,
              'init_policy_delta_zero': True, 'beta': BETA if objective != 'rft' else None,
              'entropy_factors': '(1 + H_t) / mean_over_full_completion(1 + H)' if objective == 'entropy_dpo' else None}
    atomic_json(root / f'{name}.json', result)
    return result


def run(args):
    import torch

    guard_gpu(torch)
    torch.set_float32_matmul_precision('highest')
    root = args.out
    corpus = load_data(args.bank)
    head, cache = read_cache(torch, root, corpus, args.bank)
    calibration = [q for q in corpus['questions'] if q['split'] == 'calibration']
    zero = initial(torch, head, 'rank')
    zero_kl = kl_audit(torch, head, zero, calibration, cache)
    if (zero_kl['max_question_mean_policy_to_base_nats'] > .0001 or zero['B'].count_nonzero().item() != 0
            or zero_kl['audit_plan_sha256'] != '4de5afdf935172ad5e5d56027b2cd2b7342221000e17684a396f6c598b81988a'):
        raise ValueError('The B=0 diagnostic no longer reproduces the base')
    atomic_json(root / 'b_zero.json', {'checkpoint': stage_parameter(torch, zero, root, 'b_zero'),
                  'forward_kl': zero_kl, 'init_policy_delta_zero': True})
    config = {'bank_sha256': digest(args.bank), 'cache_summary_sha256': digest(root / 'cache/summary.json'),
              'runner_sha256': digest(__file__),
              'projection_sha256': digest(Path(__file__).with_name('turn37_exit_heads_v2.py')),
              'original_frozen_cache_projection_sha256': digest(Path(__file__).with_name('turn37_exit_heads.py')),
              'token_batch_limit': TOKENS_PER_STEP, 'vocab_chunk': VOCAB_CHUNK,
              'kl_cap': KL_CAP, 'arms': {name: list(details) for name, details in ARMS.items()},
              'fit_scope': '96 fit questions, select one complete pass or zero by fixed held-out objective and KL on 24 support questions; complete selected pass refit on all 120',
              'full_native_completion_tokens': True, 'synthetic_eos': False}
    if (root / 'training_contract.json').is_file() and read_json(root / 'training_contract.json') != config:
        raise ValueError('Refusing to alter the fixed exit training protocol')
    atomic_json(root / 'training_contract.json', config)
    outputs = {}
    for name in ARMS:
        atomic_json(root / 'status.json', {'status': 'TRAINING', 'current': name, 'complete': sorted(outputs)})
        stored = root / f'{name}.json'
        if stored.is_file():
            result = read_json(stored)
            if result['checkpoint']['sha256'] != digest(root / result['checkpoint']['path']):
                raise ValueError('Previously completed weights changed')
        else:
            result = arm_run(torch, name, corpus['questions'], head, cache, root)
        outputs[name] = result['checkpoint']
    atomic_json(root / 'summary.json', {'status': 'COMPLETE', 'checkpoints': outputs,
                  'b_zero_sha256': digest(root / 'checkpoints/b_zero.pt'), 'training_contract_sha256': digest(root / 'training_contract.json')})
    atomic_json(root / 'status.json', {'status': 'COMPLETE'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    with (args.out / 'train.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == '__main__':
    main()
