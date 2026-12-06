#!/usr/bin/env python3
"""Preserve the first BKS same-center serving pair and release the migration GPUs."""

import argparse
from datetime import datetime, timezone
import fcntl
from pathlib import Path
import subprocess
import time

from blackbox_factorial import novel, paired
from formal_discovery import atomic_json, digest, read_json
from formal_serving import weighted_winner

BRANCHES = ('adaptive', 'static')
TEST_COUNT, K = 256, 10


def recheck_serving(receipt, question_count, k):
    audit = receipt['vote_identity']
    mass = receipt['weight_mass']
    priority = receipt['fixed_tie_priority']
    if (receipt['k'] != k or receipt['temperature'] != 0 or not audit['checked'] or audit['flips'] != 0
            or len(mass) != k or any(type(w) is not int or w <= 0 for w in mass)
            or len(set(mass)) != 1 or sorted(priority) != list(range(k))
            or len(set(receipt['voter_ids'])) != k):
        raise ValueError('Expected a full, uniform, zero-flip T=0 serving receipt')
    stream = receipt['decoded_rows'] + audit['audit_rows']
    by_slot = {(r['q'], r['member']): r for r in stream}
    expected = {(q, slot) for q in range(question_count) for slot in range(k)}
    if len(stream) != len(expected) or set(by_slot) != expected:
        raise ValueError('Expected a complete unique full ballot matrix')
    questions = receipt['questions']
    if [r['q'] for r in questions] != list(range(question_count)):
        raise ValueError('Question IDs differ from the ordered locked panel')
    for q, row in enumerate(questions):
        votes = [by_slot[q, slot] for slot in range(k)]
        winner = weighted_winner({slot: ticket['answer'] for slot, ticket in enumerate(votes)}, mass, priority)
        full_correct = bool(winner and any(v['answer'] == winner and v['correct'] for v in votes))
        if (winner != row['answer'] or full_correct != row['correct']
                or any(v['correct'] for v in votes) != row['full_answer_coverage']):
            raise ValueError(f'Recomputed winner or coverage differs at question {q}')
    return questions


def same_center(pools):
    centers = [pools[branch]['gates'][-1]['scout_center_terms'] for branch in BRANCHES]
    budgets = [tuple(pools[branch]['offline'][field] for field in ('pairs', 'generated_token_ceiling'))
               for branch in BRANCHES]
    return centers == [[], []] and budgets[0] == budgets[1]


def verify_reference(folder, archive):
    manifest_path = folder/'contract.json'
    base_path = archive/'serving/base_k50_batched.json'
    redraw_path = archive/'base_redraw_novel_rescue.json'
    split_path = archive/'split.json'
    manifest = read_json(manifest_path)
    for key, path in (('base_k50_sha256', base_path), ('redraw_sha256', redraw_path), ('split_sha256', split_path)):
        if manifest[key] != digest(path):
            raise ValueError(f'Frozen evidence failed {key} validation')
    if read_json(folder/'adaptive_wave3_trigger.json')['run']:
        raise ValueError('Wave 3 succeeded and is outside this first-pair handoff')
    pools = {branch: read_json(folder/f'pools/{branch}_w2.json') for branch in BRANCHES}
    if not same_center(pools):
        raise ValueError('Wave 2 same-center or matched-offline-budget precondition failed')
    return manifest, pools, base_path, redraw_path


def audit_pair(folder, archive):
    manifest_path = folder/'contract.json'
    manifest, pools, base_path, redraw_path = verify_reference(folder, archive)
    base = read_json(base_path)['questions']
    if [r['q'] for r in base] != list(range(TEST_COUNT)):
        raise ValueError('Baseline rows do not match the ordered locked panel')
    base_wins = [r['correct'] for r in base]
    base_coverage = [r['full_answer_coverage'] for r in base]
    zero = [q for q, hit in enumerate(base_coverage) if not hit]
    redraw = next(r for r in read_json(redraw_path)['results']
                  if r['reference_sha256'] == manifest['base_k50_sha256'])['prefix']['50']
    redraw_wins = set(redraw['winner_novel_rescue_qids'])
    if redraw['base_zero_hit_questions'] != len(zero) or not redraw_wins <= set(zero):
        raise ValueError('Base redraw reference uses another zero-hit subset')
    arms, flags, rosters = {}, {}, {}
    for branch in BRANCHES:
        path = folder/f'serving/{branch}_w2_k10.json'
        receipt = read_json(path)
        rows = recheck_serving(receipt, TEST_COUNT, K)
        flags[branch] = [r['correct'] for r in rows]
        coverage = [r['full_answer_coverage'] for r in rows]
        rosters[branch] = set(receipt['voter_ids'])
        arms[branch] = {name: receipt[name] for name in ('accuracy_pct', 'mean_calls', 'allocated_one_gpu_s',
                         'generated_tokens', 'voter_ids')} | {
            'coverage_pct': 100*sum(coverage)/TEST_COUNT,
            'aggregation_loss_pp': 100*(sum(coverage)-sum(flags[branch]))/TEST_COUNT,
            'vs_archived_base_k50': paired(flags[branch], base_wins),
            'novel_winner_vs_redraw': paired([flags[branch][q] for q in zero], [q in redraw_wins for q in zero]),
            'novel_rescue': novel(flags[branch], coverage, base_coverage),
            'zero_flips_rechecked': True, 'receipt_sha256': digest(path)}
    return {'manifest_sha256': digest(manifest_path), 'arms': arms, 'k': K, 'temperature': 0.,
            'center_terms': [], 'offline_pairs_each': pools['static']['offline']['pairs'],
            'shared_voter_ids': sorted(rosters['static'] & rosters['adaptive']),
            'base_redraw_zero_hit_count': len(zero), 'base_redraw_winner_qids': sorted(redraw_wins),
            'adaptive_minus_static': paired(flags['adaptive'], flags['static']),
            'adaptive_minus_static_novel': paired([flags['adaptive'][q] for q in zero], [flags['static'][q] for q in zero]),
            'interpretation': 'Same frozen center, independently screened rosters. Differences do not estimate center migration.'}


def migration_sessions(folder):
    active = []
    for branch in BRANCHES:
        session = f'=thrift_bks_migration_{branch}'
        details = subprocess.run(['tmux', 'list-panes', '-t', session, '-F', '#{pane_start_command}'],
                                 capture_output=True, text=True)
        if details.returncode:
            if 'can\'t find' in details.stderr or 'no server running' in details.stderr:
                continue
            raise RuntimeError(details.stderr.strip())
        command = details.stdout.strip()
        if ('bks_multibranch_migration.py' not in command or str(folder) not in command
                or '--branch' not in command or branch not in command or '\n' in command):
            raise ValueError(f'Migration session identity does not match {session}')
        active.append(session)
    return active


def release_ready_branches(folder):
    """Release only a branch whose whole first serving arm passes the audit."""
    active = set(migration_sessions(folder))
    ready = []
    for branch in BRANCHES:
        session = f'=thrift_bks_migration_{branch}'
        receipt = folder/f'serving/{branch}_w2_k10.json'
        if session in active and receipt.is_file():
            recheck_serving(read_json(receipt), TEST_COUNT, K)
            subprocess.run(['tmux', 'kill-session', '-t', session], check=True)
            ready.append(session)
    return ready


def handoff(folder, archive, poll):
    marker = folder/'budget_trim.json'
    with (folder/'first_pair_handoff.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = read_json(marker) if marker.is_file() else {}
        if previous.get('status') == 'TRIMMED_AFTER_FIRST_PAIR':
            return
        required = [folder/f'serving/{branch}_w2_k10.json' for branch in BRANCHES]
        released = set(previous.get('released_sessions', ()))
        verify_reference(folder, archive)
        while not all(p.is_file() for p in required):
            present = [p.name for p in required if p.is_file()]
            released.update(release_ready_branches(folder))
            atomic_json(marker, {'status': 'WAITING_FOR_FIRST_PAIR', 'completed': present,
                                 'released_sessions': sorted(released),
                                 'updated_utc': datetime.now(timezone.utc).isoformat()})
            if not migration_sessions(folder) and not all(p.is_file() for p in required):
                raise RuntimeError('Both migration sessions exited before the first audited serving pair')
            time.sleep(poll)
        result = audit_pair(folder, archive)
        active = migration_sessions(folder)
        atomic_json(marker, result | {'status': 'FIRST_PAIR_AUDITED', 'planned_stop_sessions': active,
                                      'released_sessions': sorted(released)})
        released.update(release_ready_branches(folder))
        atomic_json(marker, result | {'status': 'TRIMMED_AFTER_FIRST_PAIR', 'stopped_sessions': sorted(released),
                                     'updated_utc': datetime.now(timezone.utc).isoformat()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', required=True, type=Path)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--poll', default=2., type=float)
    args = parser.parse_args()
    handoff(args.folder.resolve(), args.archive.resolve(), args.poll)


if __name__ == '__main__':
    main()
