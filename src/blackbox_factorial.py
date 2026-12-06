#!/usr/bin/env python3
"""Replay a fixed 20-ballot weight × decoding factorial from a frozen Stage-3 pool."""

import argparse
from collections import defaultdict
import fcntl
from pathlib import Path
import time

import numpy as np

from formal_discovery import Runtime, atomic_json, digest, read_json
from weighted_vote_replay import canonical_groups, tandem_order, vote

EXPERT_COUNTS = (2, 4, 5, 10, 20)
RANDOM_ROSTER_SEED = 314159
BUDGET = 20
BASE = -1


def policies(correct, temperature):
    if len(correct) < max(EXPERT_COUNTS) or temperature <= 0:
        raise ValueError('The factorial requires 20 available experts and positive sampling temperature')
    random_order = np.random.default_rng(RANDOM_ROSTER_SEED).permutation(len(correct))
    # Committee membership is nested, and tie order depends only on frozen pool order.
    orders = {'top': list(range(len(correct))), 'tandem': tandem_order(correct, 20), 'random': random_order}
    result = [{'name': 'base_1x20', 'group': 'base', 'experts': 1, 'repeats': 20,
               'temperature': temperature, 'tickets': [[BASE, draw] for draw in range(BUDGET)]}]
    for group, order in orders.items():
        for experts in EXPERT_COUNTS:
            repeats = BUDGET // experts
            for t in (temperature, 0.) if experts == 20 else (temperature,):
                result.append({'name': f'{group}_{experts}x{repeats}' + ('_greedy' if t == 0 else ''),
                               'group': group, 'experts': experts, 'repeats': repeats, 'temperature': t,
                               'tickets': [[int(i), draw] for i in sorted(order[:experts]) for draw in range(repeats)]})
    return result


def tickets_needed(rules):
    return {(index, draw, rule['temperature']) for rule in rules for index, draw in rule['tickets']}


def replay(policy, cache, question_count):
    ballots = [cache[(i, draw, policy['temperature'])] for i, draw in policy['tickets']]
    if not all([r['q'] for r in rows] == list(range(question_count)) for rows in ballots):
        raise ValueError('Ballot receipts must cover the exact ordered question panel')
    groups = canonical_groups([[r['answer'] for r in rows] for rows in ballots])
    correct = np.asarray([[r['correct'] for r in rows] for rows in ballots], dtype=bool)
    lengths = np.asarray([[r['tokens'] for r in rows] for rows in ballots], dtype=int)
    result = vote(groups, correct, np.asarray(policy.get('weights', [1] * len(ballots)), dtype=int),
                  tie_priority=policy.get('tie_priority'))
    coverage = correct.any(axis=0)
    accuracy = result['wins']
    if result['flips'] or np.any(accuracy & ~coverage):
        raise AssertionError('Exact stopping or vote decomposition failed')
    return policy | {'accuracy_pct': float(100 * accuracy.mean()), 'coverage_pct': float(100 * coverage.mean()),
                     'aggregation_loss_pp': float(100 * (coverage & ~accuracy).mean()),
                     'winner_correct': accuracy.tolist(), 'oracle_coverage': coverage.tolist(),
                     'full_generated_tokens': int(lengths.sum()), 'exact_flips': result['flips'],
                     'replay_mean_calls': float(result['calls'].mean()),
                     'replay_generated_tokens': int(lengths[np.arange(len(ballots))[:, None] < result['calls']].sum())}


def paired(wins, reference):
    diff = np.asarray(wins, dtype=int) - np.asarray(reference, dtype=int)
    sample = np.random.default_rng(2861).integers(0, len(diff), size=(5000, len(diff)))
    return {'accuracy_delta_pp': float(100 * diff.mean()),
            'paired_bootstrap_95_pp': (100 * np.quantile(diff[sample].mean(axis=1), [.025, .975])).tolist(),
            'rescued': int((diff == 1).sum()), 'lost': int((diff == -1).sum())}


def weight_endpoints(cells):
    single_draw = [cell for cell in cells if cell['experts'] == BUDGET and cell['name'] != 'frozen_replication']
    greedy = [cell for cell in single_draw if cell['temperature'] == 0]
    strongest = lambda cells: max(cells, key=lambda cell: cell['accuracy_pct'])
    return strongest(greedy), strongest(single_draw)


def novel(wins, coverage, base_coverage):
    missed = ~np.asarray(base_coverage, dtype=bool)
    attempts = int(missed.sum())
    rescued = np.flatnonzero(missed & np.asarray(wins, dtype=bool))
    return {'base_zero_hit_questions': attempts, 'winner_rescues': len(rescued),
            'winner_rescue_pct': float(100 * len(rescued) / attempts) if attempts else None,
            'winner_rescue_qids': rescued.tolist(),
            'any_correct_ballot_rescues': int((missed & np.asarray(coverage, dtype=bool)).sum())}


def rng_slot(candidate, draw):
    return (candidate + 1) * BUDGET + draw


def shard_groups(groups, workers, rank):
    shards = [[] for _ in range(workers)]
    sizes = [0] * workers
    for group in sorted(groups, key=lambda key: (-len(groups[key]), key)):
        worker = sizes.index(min(sizes))
        shards[worker].append(group)
        sizes[worker] += len(groups[group])
    return sorted(shards[rank])


def ticket_path(out, panel, index, draw, temp):
    return out / panel / f'candidate{index}_draw{draw}_t{temp:g}.json'


def wait_for(paths):
    start = time.monotonic()
    while not all(path.is_file() for path in paths):
        if time.monotonic() - start > 7200:
            raise TimeoutError(f'Incomplete shard synchronization. Missing: {[str(p) for p in paths if not p.is_file()][:4]}')
        time.sleep(10)


def collect(runtime, out, pool, rules, panel, workers, rank):
    wanted = defaultdict(list)
    for i, draw, temp in sorted(tickets_needed(rules), key=lambda key: (key[0], key[2], key[1])):
        wanted[(i, temp)].append(draw)
    groups = shard_groups(wanted, workers, rank)
    total = sum(len(wanted[key]) for key in groups)
    completed = 0
    n = len(runtime.split[panel])
    # Bound each request to at most 512 sequences; the engine uses its existing batching contract.
    for i, temp in groups:
        descriptor = None if i == BASE else (pool[i]['seed'], pool[i]['sigma'])
        draws = wanted[(i, temp)]
        missing = [d for d in draws if not ticket_path(out, panel, i, d, temp).exists()]
        chunk_size = max(1, 512 // n)
        for start in range(0, len(missing), chunk_size):
            chunk = missing[start:start + chunk_size]
            assignments = [(rng_slot(i, d), q) for d in chunk for q in range(n)]
            started = time.perf_counter()
            generated = runtime.generate(panel, assignments, temperature=temp, perturbation=descriptor,
                                         stream={'dev': 57, 'test': 58}[panel])
            elapsed = time.perf_counter() - started
            if sorted((r['member'], r['q']) for r in generated) != assignments:
                raise ValueError('Unexpected or missing generation assignments')
            for d in chunk:
                rows = sorted((r for r in generated if r['member'] == rng_slot(i, d)), key=lambda r: r['q'])
                if not all(len(r['token_ids']) == r['tokens'] and 'finish_reason' in r for r in rows):
                    raise ValueError('Expected raw trace capture for all ballots')
                atomic_json(ticket_path(out, panel, i, d, temp),
                            {'rows': rows, 'allocated_gpu_s_share': elapsed / len(chunk)})
        completed += len(draws)
        atomic_json(out / f'worker{rank}_status.json', {'state': panel.upper(), 'completed_tickets': completed,
                                                       'total_tickets': total, 'last_candidate': i})
        print(f'{panel}: {completed}/{total} tickets', flush=True)


def full_cache(out, rules, panel):
    paths = {key: ticket_path(out, panel, *key) for key in tickets_needed(rules)}
    wait_for(list(paths.values()))
    cache, seconds = {}, 0.
    for key, path in paths.items():
        record = read_json(path)
        cache[key] = record['rows']
        seconds += record['allocated_gpu_s_share']
    return cache, seconds


def build_runtime(contract, settings, split):
    if contract.get('backend') == 'vllm_multilora_unmerged':
        from bks_blackbox_probe import RawLoRARuntime

        override = {'gpu_util': settings['gpu_util']} if settings['gpu_util'] is not None else {}
        return RawLoRARuntime(contract | override, split)
    engine_settings = {key: settings[key] for key in ('gpu_util', 'max_num_seqs', 'max_num_batched_tokens')}
    return Runtime(contract | engine_settings | {'retain_raw_ballots': True}, split)


def run(source, out, workers, rank, replication_rule, recipe=None):
    settings = read_json(source / 'serving/settings.json')
    split = read_json(source / 'split.json')
    split_hash = digest(source / 'split.json')
    if split_hash != settings['split_sha256'] or tuple(len(split[p]) for p in ('support', 'dev', 'test')) != (120, 64, 256):
        raise ValueError('Frozen split does not match formal receipts')
    contract = read_json(source / 'contract.json')
    pool = read_json(source / 'discovery.json')['primary']['candidates']
    if len(pool) != 48:
        raise ValueError('Expected the 48 complete Stage-3 candidates')
    t = read_json(source / 'serving/calibration.json')['50']['selected_temperature']
    rules = policies(np.asarray([r['correct'] for r in pool], dtype=bool), t)
    frozen_replication = None
    if recipe:
        from dual_axis_tandem import weights_from_support

        source_rule = next(rule for rule in rules if rule['name'] == recipe['rule'])
        frozen_replication = source_rule | {'name': 'frozen_replication',
            'temperature': recipe['temperature'], 'weight_rule': recipe['weight_rule']}
        roster = [pool[i]['correct'] for i, _ in source_rule['tickets']]
        weight = weights_from_support(np.mean(roster, axis=1), recipe['weight_rule'])
        order = sorted(range(len(weight)), key=lambda slot: -weight[slot])
        frozen_replication['tickets'] = [source_rule['tickets'][slot] for slot in order]
        frozen_replication['weights'] = [weight[slot] for slot in order]
        rules.append(frozen_replication)
    base_receipt = source / 'serving/base_k50_batched.json'
    runtime_files = ['formal_discovery.py']
    if contract.get('backend') == 'vllm_multilora_unmerged':
        runtime_files += ['bks_blackbox_probe.py', 'formal_lora_runtime.py', 'speclr_smoke.py']
    marker = {'split_sha256': split_hash, 'pool_sha256': digest(source / 'discovery.json'),
              'runner_sha256': digest(__file__), 'source_contract_sha256': digest(source / 'contract.json'),
              'runtime_sha256': {name: digest(Path(__file__).with_name(name)) for name in runtime_files},
              'workers': workers, 'replication_rule': replication_rule, 'replication_recipe': recipe, 'archived_k50_sha256': digest(base_receipt), 'rules': rules, 'extra_discovery_gpu_s': 0,
              'selection': 'best interior dev accuracy, then lowest full-token use, then rule name',
              'rng': 'Distinct across experts/draws and panels; same ticket replays paired across policies'}
    contract_path = out / 'contract.json'
    if rank == 0 and not contract_path.exists():
        atomic_json(contract_path, marker)
    wait_for([contract_path])
    if read_json(contract_path) != marker:
        raise ValueError('Existing receipts are from another experiment contract')
    runtime = build_runtime(contract, settings, split)
    atomic_json(out / f'worker{rank}_status.json', {'state': 'READY', 'setup_s': runtime.setup_s})
    collect(runtime, out, pool, rules, 'dev', workers, rank)
    selection_path = out / 'selection.json'
    if rank == 0:
        cache, seconds = full_cache(out, rules, 'dev')
        dev_results = [replay(rule, cache, len(split['dev'])) for rule in rules]
        interior = min((r for r in dev_results if 1 < r['experts'] < 20 and r['name'] != 'frozen_replication'),
                       key=lambda r: (-r['accuracy_pct'], r['full_generated_tokens'], r['name']))
        if replication_rule is not None and replication_rule not in {r['name'] for r in dev_results if 1 < r['experts'] < 20}:
            raise ValueError('Replication rule is not an interior grid cell')
        selection = {'dev_selected_interior': interior['name'], 'primary_interior': replication_rule or interior['name']}
        if selection_path.exists() and read_json(selection_path) != selection:
            raise ValueError('Dev selection changed after test may have begun')
        atomic_json(out / 'dev_summary.json', {'results': dev_results, 'allocated_gpu_s': seconds} | selection)
        atomic_json(selection_path, selection)
        del cache
    wait_for([selection_path])
    selection = read_json(selection_path)
    collect(runtime, out, pool, rules, 'test', workers, rank)
    atomic_json(out / f'worker{rank}_status.json', {'state': 'COMPLETE'})
    if rank != 0:
        return
    cache, seconds = full_cache(out, rules, 'test')
    test_results = [replay(rule, cache, len(split['test'])) for rule in rules]
    baseline = read_json(base_receipt)['questions']
    if [r['q'] for r in baseline] != list(range(len(split['test']))):
        raise ValueError('Archived baseline rows are out of order')
    by_name = {r['name']: r for r in test_results}
    base_wins = [r['correct'] for r in baseline]
    base_coverage = [r['full_answer_coverage'] for r in baseline]
    for result in test_results:
        result['versus_archived_base_k50'] = paired(result['winner_correct'], base_wins)
        result['versus_base_1x20'] = paired(result['winner_correct'], by_name['base_1x20']['winner_correct'])
        result['novel_rescue'] = novel(result['winner_correct'], result['oracle_coverage'], base_coverage)
    pure_weight, best_single_draw = weight_endpoints(test_results)
    winner = by_name[selection['primary_interior']]
    contrasts = {'versus_best_pure_weight': paired(winner['winner_correct'], best_single_draw['winner_correct']),
                 'versus_base_1x20': winner['versus_base_1x20'],
                 'versus_archived_base_k50': winner['versus_archived_base_k50']}
    replication = None if frozen_replication is None else by_name['frozen_replication'] | {
        'versus_same_roster_t0': paired(by_name['frozen_replication']['winner_correct'], replay(
            frozen_replication | {'temperature': 0.}, cache, len(split['test']))['winner_correct'])
        if frozen_replication['experts'] == 20 else None}
    atomic_json(out / 'summary.json', selection | {'frozen_replication_result': replication,'archived_base_k50_accuracy_pct': float(100 * np.mean(base_wins)),
                'results': test_results, 'test_allocated_gpu_s': seconds, 'best_pure_weight_cell': best_single_draw['name'],
                'weight_endpoints': {'strongest_single_draw_including_sampling': best_single_draw['name'],
                    'greedy_only': pure_weight['name'],
                    'versus_greedy_only': paired(winner['winner_correct'], pure_weight['winner_correct'])},
                'interior_gate_contrasts': contrasts,
                'interior_point_estimates_all_positive': all(c['accuracy_delta_pp'] > 0 for c in contrasts.values())})
    atomic_json(out / 'status.json', {'state': 'COMPLETE'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--replication-rule')
    parser.add_argument('--recipe-rule')
    parser.add_argument('--recipe-temperature', type=float, default=.3)
    parser.add_argument('--recipe-weight', choices=('uniform', 'mild', 'softmax'), default='uniform')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--rank', type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.rank < args.workers:
        parser.error('rank must be in [0, workers)')
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / f'worker{args.rank}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        recipe = None if args.recipe_rule is None else {'rule': args.recipe_rule, 'temperature': args.recipe_temperature,
                                                        'weight_rule': args.recipe_weight}
        run(args.source.resolve(), args.out.resolve(), args.workers, args.rank, args.replication_rule, recipe)


if __name__ == '__main__':
    main()
