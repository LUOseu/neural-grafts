#!/usr/bin/env python3
"""Authorize a Turn41 formal recipe using its own two-step support-only smoke."""

import argparse
import math
from pathlib import Path

from formal_discovery import atomic_json, digest, read_json
from turn37_data import SUPPORT_SHA as MATH_SUPPORT_SHA
from turn40_data import COUNTDOWN_SUPPORT_SHA


SMOKE = {
    'countdown': (COUNTDOWN_SUPPORT_SHA, 1024, ['186', '187']),
    'math': (MATH_SUPPORT_SHA, 2048, ['counting_and_probability/train:1', 'geometry/train:629']),
}


def decide(path, task, arm, lr):
    support_sha, cap, questions = SMOKE[task]
    summary_path, contract_path = path / 'summary.json', path / 'contract.json'
    summary, contract = read_json(summary_path), read_json(contract_path)
    gate = read_json(path / 'merge_gate.json')
    steps = [path / f'step_{i:03d}.json' for i in (1, 2)]
    rows = [read_json(p) for p in steps]
    inputs = {'task': task, 'arm': arm, 'lr': lr, 'rank': 16, 'alpha': 32,
              'support_count': 120, 'group_size': 8, 'steps': 2,
              'support_per_step': 1, 'micro_reuse_updates': 4, 'kl_beta': 0.02,
              'support_manifest_sha256': support_sha, 'cap_new_tokens': cap,
              'named_smoke_questions': questions}
    reasons = []
    if any(contract.get(k) != value for k, value in inputs.items()):
        reasons.append('CONTRACT')
    if (summary.get('status') != 'COMPLETE' or summary.get('optimizer_updates') != 8
            or summary.get('rollout_steps') != 2 or summary.get('rollouts') != 16
            or summary.get('contract_sha256') != digest(contract_path)
            or summary.get('receipt_sha256') != {p.name: digest(p) for p in steps}):
        reasons.append('INCOMPLETE_OR_STALE_SMOKE')
    if not all(row.get('step') == i and [str(q) for q in row['questions']] == [questions[i - 1]]
               and row['old_live_values_checked'] == row['completion_tokens'] > 0
               and len(row['rewards']) == 8 and set(row['rewards']) <= {0, 1}
               and 0 <= row['cap_count'] <= 8
               and [u['inner_update'] for u in row['updates']] == [1, 2, 3, 4]
               for i, row in enumerate(rows, 1)):
        reasons.append('RECEIPT_INTEGRITY')
    post_kl = [r['post_update_kl_nats'] for r in rows]
    pre_kl = [u['kl_current_to_reference_nats'] for r in rows for u in r['updates']]
    valid_kl = all(math.isfinite(x) and -1.0e-6 <= x <= 0.15 for x in pre_kl + post_kl)
    if not valid_kl:
        reasons.append('KL_GUARD')
    elif max(post_kl) <= 1.0e-6:
        reasons.append('NO_MEASURABLE_POLICY_MOVEMENT')
    gradients = [u['grad_norm'] for r in rows for u in r['updates']]
    if not all(math.isfinite(x) and x >= 0 for x in gradients):
        reasons.append('INVALID_GRADIENT')
    if not any(r['mixed_group_count'] == 1 and len(set(r['rewards'])) == 2
               and any(u['grad_norm'] > 0 for u in r['updates']) for r in rows):
        reasons.append('NO_MIXED_REWARD_GRADIENT')
    if rows[-1]['cap_count'] == 8:
        reasons.append('SECOND_BATCH_ALL_CAPPED')
    ratio = gate.get('rounding_to_delta_rms')
    if gate.get('status') != 'COMPLETE' or not isinstance(ratio, (int, float)) or not 0 <= ratio < 0.20:
        reasons.append('BF16_ROUNDING')
    summary_sha = digest(summary_path)
    if gate.get('fit_summary_sha256') != summary_sha:
        reasons.append('STALE_MERGE_RECEIPT')
    return {
        'status': 'BLOCKED' if reasons else 'PASS', 'reasons': reasons, 'recipe': inputs,
        'smoke_summary_sha256': summary_sha, 'merge_gate_sha256': digest(path / 'merge_gate.json'),
        'rounding_to_delta_rms': ratio if isinstance(ratio, (int, float)) and math.isfinite(ratio) else None,
        'pre_update_kl_nats': pre_kl if valid_kl else [x if math.isfinite(x) else None for x in pre_kl],
        'post_update_kl_nats': post_kl if valid_kl else [x if math.isfinite(x) else None for x in post_kl],
        'terminal_kl_in_target': 0.015 <= post_kl[-1] <= 0.08,
        'reward_per_batch': [sum(r['rewards']) / 8 for r in rows],
        'capped_per_batch': [r['cap_count'] for r in rows],
        'mean_completion_tokens_per_batch': [r['completion_tokens'] / 8 for r in rows],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--smoke', type=Path, required=True)
    p.add_argument('--task', choices=SMOKE, required=True)
    p.add_argument('--arm', choices=('last2', 'last4', 'full'), required=True)
    p.add_argument('--lr', type=float, required=True)
    a = p.parse_args()
    result = decide(a.smoke, a.task, a.arm, a.lr)
    atomic_json(a.smoke / 'launch_gate.json', result)
    print(result['status'], ','.join(result['reasons']), flush=True)
    return 0 if result['status'] == 'PASS' else 3


if __name__ == '__main__':
    raise SystemExit(main())
