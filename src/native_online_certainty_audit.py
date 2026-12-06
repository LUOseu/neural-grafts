#!/usr/bin/env python3
"""Audit dev-only online-readout parity and cost against the same-bank HF reader."""

import argparse
from pathlib import Path

from blackbox_factorial import paired
from formal_discovery import atomic_json, digest, read_json
from level5_locked_native import ballot_grid, replay_bank
from math_pilot_audit import confidence_auc
from native_online_certainty import pair_receipts
from stratified_readout_audit import structure
import numpy as np


def summarize(run, calibration):
    summary = read_json(run / 'summary.json')
    contract = read_json(run / 'contract.json')
    native = read_json(run / 'dev_native_k4.json')
    live = read_json(run / 'dev_online_k4.json')
    hf = read_json(run / 'hf_reference.json')
    inputs = {name: digest(run / name) for name in ('contract.json', 'dev_native_k4.json', 'dev_online_k4.json')}
    if any(summary['input_hashes'][name] != sha or hf['source_hashes'][name] != sha for name, sha in inputs.items()):
        raise ValueError('Benchmark receipts do not match completed native, online and HF audits')
    parity = pair_receipts(native['rows'], live['rows'])
    if len(contract['questions']) != 64 or parity != summary['pairing'] or any(v for k, v in parity.items() if k != 'tickets'):
        raise ValueError('Draft live reader changed a dev trajectory')
    raw_bank = ballot_grid(native['rows'], 64, 4)
    tickets = [row for group in raw_bank for row in group]
    weights = read_json(calibration)
    if weights.get('scope') != 'support-only original 120x8 Qwen archive, no labels or held-out confidence used':
        raise ValueError('Require the fixed Qwen support-only preboxed certainty calibration')
    rules = {}
    for name, rows in (('online', live['rows']), ('posthoc_hf', hf['rows'])):
        scores = [(row['q'], row['slot'], row['pre_boxed_self_certainty']) for row in rows]
        vote = replay_bank(raw_bank, scores, weights, k_values=(4,))['k4']
        uniform, weighted = (vote[label] for label in ('normalized_uniform', 'normalized_certainty'))
        changes = []
        for q, (original, readout) in enumerate(zip(uniform['winner'], weighted['winner'])):
            if original == readout:
                continue
            states = structure([row['answer'] for row in raw_bank[q]], [row['correct'] for row in raw_bank[q]])
            changes.append({'q': q, 'uniform': original, 'weighted': readout,
                            'stayed_inside_tied_original_leaders': readout in states['winners'],
                            'correctness_delta': int(weighted['winner_correct'][q]) - int(uniform['winner_correct'][q])})
        rules[name] = {'decisions': vote, 'changed_winners': changes,
                       'kept_within_original_tied_leaders': sum(r['stayed_inside_tied_original_leaders'] for r in changes),
                       'paired_weighted_vs_uniform': paired(weighted['winner_correct'], uniform['winner_correct'])}
    lhs, rhs = (rules[name]['decisions']['normalized_certainty'] for name in ('online', 'posthoc_hf'))
    qids, flags = (np.asarray([row[name] for row in tickets], dtype=dtype)
                   for name, dtype in (('q', int), ('correct', bool)))
    confidence = {'online_pre_boxed_certainty': [r['pre_boxed_self_certainty'] for r in live['rows']],
                  'hf_pre_boxed_certainty': [r['pre_boxed_self_certainty'] for r in hf['rows']],
                  'hf_raw_pre_boxed_sampled_mean_logprob': [r['pre_boxed_mean_logprob'] for r in hf['rows']]}
    scores = {k: np.asarray(v, dtype=float) for k, v in confidence.items()}
    common = np.logical_and.reduce([np.isfinite(v) for v in scores.values()])
    return {'state': 'COMPLETE', 'physical_gpu_uuid': contract['gpu_uuid'], 'split': 'MATH L5 dev only', 'questions': len(raw_bank),
            'parity': parity, 'smoke': read_json(run / 'smoke_audit.json'),
            'cost': hf['accounting'] | {'warm_online_over_native_wall': summary['warm_online_over_native_wall'],
                                       'extra_online_vs_native_gpu_h': summary['elapsed_gpu_hours_increment'],
                                       'n_native_timing_replicates': 1, 'n_online_timing_replicates': 1,
                                       'scope': 'One paired serving measurement with same tickets on one 3090. '
                                                'No replicated timing confidence interval; receipt serialization is outside service timing.'},
            'vote_replays': rules, 'weighted_online_vs_hf_output_disagreements': sum(a != b for a, b in zip(lhs['winner'], rhs['winner'])),
            'weighted_online_vs_hf': paired(lhs['winner_correct'], rhs['winner_correct']),
            'score_cross_backend': hf['cross_backend_errors'],
            'first_box_marker_mismatch': hf['first_box_marker_mismatch'], 'common_finite_score_tickets': int(common.sum()),
            'question_macro_auroc': {name: confidence_auc(v, qids, flags, common) for name, v in scores.items()},
            'sampled_logprob_scope': 'HF exact sampled-token mean logprob at T=1 on the same dev token IDs. '
                                     'vLLM native returned logprobs refer to sampling-transformed logits when requested. '
                                     'The default native timing arm requested no logprobs.',
            'provenance': inputs | {'hf_reference.json': digest(run / 'hf_reference.json'),
                                     'support_calibration_sha256': digest(calibration)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--calibration', type=Path, required=True)
    args = parser.parse_args()
    atomic_json(args.run / 'cpu_audit.json', summarize(args.run, args.calibration))


if __name__ == '__main__':
    main()
