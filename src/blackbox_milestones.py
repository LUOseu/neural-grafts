#!/usr/bin/env python3
"""Summarize synced black-box experiment receipts and their replication gates."""

import argparse
import fcntl
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np

from blackbox_factorial import paired, weight_endpoints
from formal_discovery import atomic_json, digest, read_json


HERE = Path(__file__).resolve().parent


def check_rescue(base, method):
    ids = list(range(len(base)))
    if not ids or [q['q'] for q in base] != ids or [q['q'] for q in method] != ids:
        raise ValueError('Novel rescue requires the same complete ordered locked panel')
    base_wins = [q['correct'] for q in base]
    wins = [q['correct'] for q in method]
    zero_hit = [q for q in ids if not base[q]['full_answer_coverage']]
    winner_rescues = [q for q in zero_hit if wins[q]]
    ballot_rescues = [q for q in zero_hit if method[q]['full_answer_coverage']]
    return {'base_zero_hit_questions': len(zero_hit), 'winner_novel_rescue_count': len(winner_rescues),
            'winner_novel_rescue_pct': 100 * len(winner_rescues) / len(zero_hit) if zero_hit else None,
            'winner_novel_rescue_qids': winner_rescues, 'any_ballot_novel_rescue_count': len(ballot_rescues),
            'any_ballot_novel_rescue_qids': ballot_rescues, 'accuracy_pct': float(100 * np.mean(wins)),
            'coverage_pct': float(100 * np.mean([q['full_answer_coverage'] for q in method])),
            'aggregation_loss_pp': float(100 * np.mean([q['full_answer_coverage'] and not q['correct'] for q in method])),
            'paired': paired(wins, base_wins)}


def migration_gate(summary, adaptive, static):
    delta = summary['test_tandem10_adaptive_minus_static']['accuracy_delta_pp']
    changed = bool(summary['arms']['adaptive']['center_terms'])
    adaptive_qids = set(adaptive['winner_novel_rescue_qids'])
    static_qids = set(static['winner_novel_rescue_qids'])
    return {'eligible': delta > 0 and bool(adaptive_qids) and changed,
            'adaptive_minus_static_pp': delta, 'center_moved': changed,
            'adaptive_only_novel_rescue_qids': sorted(adaptive_qids - static_qids),
            'static_only_novel_rescue_qids': sorted(static_qids - adaptive_qids)}


def read_optional(path):
    return read_json(path) if path.is_file() else None


def factorial_summary(path):
    result = read_optional(path)
    if not result:
        return result
    primary = result.get('primary_interior') or result.get('dev_selected_interior')
    winner = next((row for row in result['results'] if row['name'] == primary), None)
    if winner is None:
        raise ValueError(f'Factorial receipt has no result for its frozen selection: {path}')
    pure, strongest = weight_endpoints(result['results'])
    return result | {'primary_interior': primary, 'weight_endpoints': {'strongest_single_draw_including_sampling': strongest['name'],
        'greedy_only': pure['name'], 'versus_greedy_only': paired(winner['winner_correct'], pure['winner_correct'])}}


def summarize(root):
    sprint = root / 'method_sprint/a6000'
    phase = root / 'phase23'
    formal = root / 'formal_seed2861'
    split_sha = digest(formal / 'split.json')
    base_path = formal / 'serving/base_k50_batched.json'
    base = read_json(base_path)['questions']
    if read_json(formal / 'serving/settings.json')['split_sha256'] != split_sha:
        raise ValueError('Archived baseline split failed verification')
    result = {'updated_utc': datetime.now(timezone.utc).isoformat(), 'split_sha256': split_sha,
              'archived_base_k50_sha256': digest(base_path), 'archived_base_k50_accuracy_pct': float(100 * np.mean([r['correct'] for r in base])),
              'novel_rescue_scope': 'Correct winners on questions with zero correct ballots among the archived 50 draws.',
              'phase23': read_optional(phase / 'status.json')}
    dual = sprint / 'dual_axis'
    dual_contract = read_optional(dual / 'contract.json')
    dual_status = read_optional(dual / 'status.json')
    result['dual_axis'] = {'status': dual_status, 'dev_tickets': len(list((dual / 'dev').glob('*.json'))),
                           'selection': read_optional(dual / 'locked_selection.json'), 'arms': {}}
    dual_base = read_optional(dual / 'test/base_k50_batched.json')
    for path in sorted((dual / 'test').glob('*.json')):
        if not dual_contract or dual_contract['split_sha256'] != split_sha:
            raise ValueError('Dual-axis receipts do not attest to the same split')
        if path.stem == 'base_k50_batched':
            continue
        test = read_json(path)
        if not test['vote_identity']['checked'] or test['vote_identity']['flips']:
            raise ValueError(f'Exact-stop audit failed: {path}')
        result['dual_axis']['arms'][path.stem] = check_rescue(base, test['questions']) | {
            'receipt_sha256': digest(path), 'mean_calls': test['mean_calls'], 'allocated_one_gpu_s': test['allocated_one_gpu_s'],
            'generated_tokens': test['generated_tokens'], 'exact_flips': test['vote_identity']['flips'],
            'paired_vs_live_base_k50': paired([q['correct'] for q in test['questions']],
                                              [q['correct'] for q in dual_base['questions']]) if dual_base else None}
    factorial = sprint / 'factorial_seed2861_independent'
    result['factorial'] = {'status': [read_optional(factorial / f'worker{rank}_status.json') for rank in range(2)],
                           'dev_tickets_on_disk': len(list((factorial / 'dev').glob('*.json'))),
                           'test_tickets_on_disk': len(list((factorial / 'test').glob('*.json'))),
                           'test_summary': factorial_summary(factorial / 'summary.json'),
                           'followups': read_optional(sprint / 'factorial_followups/status.json')}
    bks_probe = root / 'method_sprint/bks/blackbox_probe'
    result['bks'] = {'probe': {path.stem: read_json(path) for path in sorted(bks_probe.glob('status_gpu*.json'))},
                     'formal_campaign': read_optional(root / 'bks_lora_campaign/status.json'),
                     'formal_stages': read_optional(root / 'bks_lora_campaign/qwen_countdown_seed2861/progress.json'),
                     'llama_factorial_gate': read_optional(root / 'method_sprint/bks_factorial_followup_status.json'),
                     'llama_factorial_result': factorial_summary(root / 'method_sprint/bks/llama_factorial_seed2861/summary.json')}
    wave = phase / 'qwen7b_countdown_two_wave_seed7351'
    wave_summary = read_optional(wave / 'summary.json')
    result['two_wave'] = {'status': read_optional(wave / 'progress.json') or {'status': 'PENDING'}, 'migration_gate': None}
    if wave_summary and wave_summary.get('status') == 'COMPLETE':
        if read_json(wave / 'contract.json')['split'] != read_json(formal / 'split.json'):
            raise ValueError('2-Wave receipts do not attest to the same locked test')
        rescue = {}
        for arm in ('static', 'adaptive'):
            raw = (wave / 'serving' / f'{arm}_tandem10_exact.json')
            record = read_json(raw)
            if not record['vote_identity']['checked'] or record['vote_identity']['flips']:
                raise ValueError(f'Exact-stop audit failed: {raw}')
            rescue[arm] = check_rescue(base, record['questions']) | {'receipt_sha256': digest(raw)}
        result['two_wave'] |= {'aligned_rescue': rescue, 'summary_sha256': digest(wave / 'summary.json'),
                               'migration_gate': migration_gate(wave_summary, rescue['adaptive'], rescue['static'])}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=HERE / 'gpu_runs')
    parser.add_argument('--watch', type=float, metavar='SECONDS')
    args = parser.parse_args()
    target = args.root / 'method_sprint/blackbox_milestones.json'
    if not args.watch:
        atomic_json(target, summarize(args.root))
        return
    with target.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        watch(args, target)


def watch(args, target):
    while True:
        try:
            atomic_json(target, summarize(args.root))
            error = target.with_name('blackbox_milestones_error.json')
            if error.exists():
                error.unlink()
        except (OSError, ValueError, KeyError) as exc:
            atomic_json(target.with_name('blackbox_milestones_error.json'),
                        {'error': str(exc), 'updated_utc': datetime.now(timezone.utc).isoformat()})
        time.sleep(args.watch)


if __name__ == '__main__':
    main()
