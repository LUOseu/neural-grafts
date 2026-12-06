#!/usr/bin/env python3
"""Verify immutable v1 artifacts eligible for the isolated Level 5 restart."""

import argparse
from pathlib import Path

from formal_discovery import atomic_json, digest, read_json


def verify_stage(path, expected):
    contract_path = path / 'contract.json'
    summary_path = path / 'summary.json'
    contract = read_json(contract_path)
    for key, value in expected.items():
        if contract.get(key) != value:
            raise ValueError(f'{path} has incompatible {key}')
    summary = read_json(summary_path)
    hashes = summary.get('receipt_sha256', {})
    if (summary.get('status') != 'COMPLETE' or summary.get('contract_sha256') != digest(contract_path)
            or len(hashes) != 16):
        raise ValueError(f'{path} is not a completed four-slot artifact for all 64 dev questions')
    for name, checksum in hashes.items():
        if Path(name).name != name or digest(path / 'receipts' / name) != checksum:
            raise ValueError(f'{path} has changed receipt {name}')
    return {'path': str(path), 'summary_sha256': digest(summary_path),
            'contract_sha256': digest(contract_path), 'receipt_count': len(hashes)}


def verify_reuse(old, release, role):
    expected = {'panel': 'dev', 'action_sha256': 'base', 'seed': 991823, 'slots': 4,
                'per_ticket_cap': 2048, 'temperature': [.6] * 4, 'ingress': 16,
                'manifest_sha256': digest(release / 'math_l5_dev64.json'),
                'runner_sha256': digest(release / 'level5_rollout.py'),
                'judge_sha256': digest(release / 'math_pilot_data.py')}
    old_shared = old / 'shared' / 'base_first'
    result = {'shared': verify_stage(old_shared, expected | {'stage': 'shared', 'pooled_cap': 8192})}
    if role == 'lora':
        old_lora = old / 'lora'
        result['base_second'] = verify_stage(old_lora / 'free' / 'base',
                                             expected | {'stage': 'second', 'pooled_cap': 4096})
        policy_path = old_lora / 'psv_policy.json'
        policy = read_json(policy_path)
        checks = {'screen_panel': 'support', 'question_ids': list(range(16)),
                  'candidates': 8, 'temperature': 0., 'top_k': 4, 'max_tokens': 512,
                  'support_manifest_sha256': digest(release / 'math_l5_support120.json')}
        for key, value in checks.items():
            if policy.get(key) != value:
                raise ValueError(f'{policy_path} has incompatible {key}')
        library = {f'psv_{seed}' for seed in range(260551, 260559)}
        scores = policy['scores']
        if len(scores) != len(library) or {row['member'] for row in scores} != library:
            raise ValueError(f'{policy_path} does not cover the original frozen PSV library')
        ranked = sorted(scores, key=lambda row: (-row['correct'], row['member']))
        selected = [row['member'] for row in ranked[:policy['top_k']]]
        if policy['selected_members'] != selected:
            raise ValueError(f'{policy_path} disagrees with the frozen PSV ranking')
        result['psv'] = {'path': str(policy_path), 'policy_sha256': digest(policy_path),
                         'selected_members': selected}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--old', type=Path, required=True)
    parser.add_argument('--release', type=Path, required=True)
    parser.add_argument('--role', choices=('residual', 'lora'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    atomic_json(args.out, verify_reuse(args.old, args.release, args.role))


if __name__ == '__main__':
    main()
