#!/usr/bin/env python3
"""Measure preregistered test-only joint weight and token sampling on a frozen panel."""

import argparse
from collections import defaultdict
import fcntl
from pathlib import Path
import random
import time


from blackbox_archive import pairwise_error
from blackbox_factorial import BASE, BUDGET, novel, paired, replay, rng_slot, ticket_path, tickets_needed
from formal_discovery import Runtime, atomic_json, digest, read_json

COUNTS = (5, 4, 10, 20)
SIGMAS = (.0005, .001, .002)
HERE = Path(__file__).resolve().parent


def plan(sigmas, temperatures, seed, *, minimal=False):
    if len(set(sigmas)) != len(sigmas) or min(sigmas) <= 0:
        raise ValueError('Expected a distinct positive sigma grid')
    if len(set(temperatures)) != len(temperatures) or not all(0 < t <= 1 for t in temperatures):
        raise ValueError('Expected distinct positive temperatures')
    directions = random.Random(seed).sample(range(2**31), BUDGET)
    pool = [(direction, sigma) for sigma in sigmas for direction in directions]
    rules = []

    def add(name, sigma, m, t, indices):
        r = BUDGET // m
        rules.append({'name': name, 'sigma': sigma, 'experts': m, 'repeats': r,
                      'temperature': t, 'tickets': [[i, draw] for i in indices for draw in range(r)]})

    for temp in temperatures:
        add(f'base_1x20_t{temp:g}', 0., 1, temp, [BASE])
    for block, sigma in enumerate(sigmas):
        offset = block * BUDGET
        add(f's{sigma:g}_20x1_greedy', sigma, 20, 0., range(offset, offset + 20))
        for temp in temperatures:
            for m in COUNTS:
                add(f's{sigma:g}_{m}x{BUDGET//m}_t{temp:g}', sigma, m, temp, range(offset, offset + m))
    if minimal:
        required = {'base_1x20_t0.3', 's0.001_5x4_t0.3'}
        rules = [rule for rule in rules if rule['name'] in required]
        if len(rules) != 2:
            raise ValueError('The minimal comparison needs the frozen .001 sigma and .3 temperature')
    return rules, pool


def runtime_config(source, task, seed):
    original = read_json(source)
    settings = {key: original[key] for key in ('model', 'official_checkout', 'max_tokens', 'eager',
                                              'gpu_util', 'max_num_seqs', 'max_num_batched_tokens')}
    model, checkout = Path(settings['model']), Path(settings['official_checkout'])
    if digest(model/'config.json') != original['model_config_sha256']:
        raise ValueError('Model does not match the frozen Qwen configuration')
    if digest(checkout/'utils/worker_extn.py') != original['worker_sha256']:
        raise ValueError('Dense perturbation implementation differs from the original')
    handler = checkout/'data_handlers'/f'{task}.py'
    expected_judge = original['handler_sha256'] if task == 'countdown' else None
    if expected_judge and digest(handler) != expected_judge:
        raise ValueError('Countdown judge differs from the formal protocol')
    return settings | {'task': task, 'seed': seed, 'handler_sha256': digest(handler)}


def collect(runtime, out, pool, needed, panel_size, capture):
    wanted = defaultdict(list)
    for index, draw, temp in sorted(needed):
        wanted[index, temp].append(draw)
    for (index, temp), draws in wanted.items():
        perturbation = None if index == BASE else pool[index]
        missing = [d for d in draws if not ticket_path(out, 'test', index, d, temp).is_file()]
        for start in range(0, len(missing), 2):
            chunk = missing[start:start + 2]
            requests = [(rng_slot(index, draw), q) for draw in chunk for q in range(panel_size)]
            started = time.perf_counter()
            result = runtime.generate('test', requests, temperature=temp, perturbation=perturbation, stream=761)
            elapsed = time.perf_counter() - started
            if [(r['member'], r['q']) for r in result] != requests:
                raise ValueError('Unexpected test prompt or independent ballot seed')
            for draw in chunk:
                rows = [row for row in result if row['member'] == rng_slot(index, draw)]
                atomic_json(ticket_path(out, 'test', index, draw, temp),
                            {'rows': rows, 'allocated_gpu_s_share': elapsed / len(chunk)})
            capture()


def archive_reference(path, n):
    if path is None:
        return None
    result = read_json(path)
    rows = result['questions']
    if result['k'] != 50 or [r['q'] for r in rows] != list(range(n)):
        raise ValueError('Archived K50 rows are not the frozen test panel')
    return {'sha256': digest(path), 'wins': [r['correct'] for r in rows],
            'coverage': [r['full_answer_coverage'] for r in rows]}


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    panel = read_json(args.split)['test']
    if len(panel) != 256:
        raise ValueError('Expected 256 frozen test prompts')
    rules, pool = plan(tuple(args.sigmas), tuple(args.temperatures), args.seed, minimal=args.minimal)
    settings = runtime_config(args.source, args.task, args.seed)
    n = len(panel)
    source_ref = archive_reference(args.base_reference, n)
    if source_ref is not None:
        base_split = args.base_reference.parent.parent/'split.json'
        if read_json(base_split)['test'] != panel:
            raise ValueError('Archived K50 uses different frozen questions')
    manifest = {'task': args.task, 'support_count': 0, 'dev_count': 0, 'test_count': n,
                'split_sha256': digest(args.split), 'model_contract_sha256': digest(args.source),
                'runtime_sha256': digest(HERE/'formal_discovery.py'), 'runner_sha256': digest(__file__),
                'discovery_gpu_s': 0., 'label_use': 'Post-generation scoring only, no selection or tuning',
                'weight_law': 'Frozen dense Gaussian perturbation with the original worker sigma semantics',
                'noise_pool': [list(p) for p in pool], 'settings': settings, 'policies': rules,
                'seed': args.seed, 'archived_k50_sha256': source_ref['sha256'] if source_ref else None,
                'primary_recipe': {'experts': 5, 'repeats': 4, 'temperature': .3, 'sigma': .001}}
    frozen = args.out / 'contract.json'
    if frozen.is_file() and read_json(frozen) != manifest:
        raise ValueError('Frozen execution contract changed')
    atomic_json(frozen, manifest)
    needed = tickets_needed(rules)
    cache, costs, results = {}, {}, {}

    def capture():
        for key in needed - cache.keys():
            path = ticket_path(args.out, 'test', *key)
            if path.is_file():
                data = read_json(path)
                if any(r['member'] != rng_slot(*key[:2]) for r in data['rows']):
                    raise ValueError(f'Checkpoint ballot identity differs at {path}')
                cache[key] = data['rows']
                costs[key] = data['allocated_gpu_s_share']
        atomic_json(args.out/'status.json', {'state': 'RUNNING', 'completed_tickets': len(cache),
                                             'total_tickets': len(needed), 'completed_cells': len(results)})
        for rule in rules:
            key = rule['name']
            if key not in results and tickets_needed([rule]) <= cache.keys():
                result = replay(rule, cache, n)
                flags = [[row['correct'] for row in cache[(i, d, rule['temperature'])]] for i, d in rule['tickets']]
                results[key] = result | {'error': pairwise_error(flags)}
        for result in results.values():
            if source_ref:
                result['versus_archived_base_k50'] = paired(result['winner_correct'], source_ref['wins'])
                result['novel_rescue'] = novel(result['winner_correct'], result['oracle_coverage'], source_ref['coverage'])
            if result['sigma'] and result['temperature']:
                base = results.get(f'base_1x20_t{result["temperature"]:g}')
                greedy = results.get(f's{result["sigma"]:g}_20x1_greedy')
                if base:
                    result['versus_matched_base_1x20'] = paired(result['winner_correct'], base['winner_correct'])
                if greedy:
                    result['versus_same_sigma_greedy_20x1'] = paired(result['winner_correct'], greedy['winner_correct'])
        if results:
            atomic_json(args.out/'summary.json', {'status': 'COMPLETE' if len(results) == len(rules) else 'PARTIAL',
                'discovery_gpu_s': 0., 'total_ticket_gpu_s': sum(costs.values()), 'primary_recipe': manifest['primary_recipe'],
                'completed_cells': len(results), 'total_cells': len(rules), 'results': list(results.values()),
                'contract_sha256': digest(frozen)})

    capture()
    if len(results) != len(rules):
        runtime = Runtime(settings, {'support': [], 'dev': [], 'test': panel})
        atomic_json(args.out/f'engine_setup_{time.time_ns()}.json', {'allocated_gpu_s': runtime.setup_s})
        # Finish matched base controls, then the predeclared treatment, then the sensitivity grid.
        primary = [rule for rule in rules if rule['sigma'] == .001 and
                   (rule['temperature'] == 0. or rule['experts'] == 5 and rule['temperature'] == .3)]
        for block in ([r for r in rules if not r['sigma']], primary, rules):
            collect(runtime, args.out, pool, tickets_needed(block), n, capture)
    atomic_json(args.out/'status.json', {'state': 'COMPLETE', 'completed_tickets': len(cache),
                                         'total_tickets': len(needed), 'completed_cells': len(results)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('source', 'split', 'out'):
        parser.add_argument(f'--{field}', type=Path, required=True)
    parser.add_argument('--base-reference', type=Path)
    parser.add_argument('--task', choices=('countdown', 'gsm8k'), required=True)
    parser.add_argument('--seed', type=int, default=75113)
    parser.add_argument('--sigmas', nargs='+', type=float, default=SIGMAS)
    parser.add_argument('--temperatures', nargs='+', type=float, default=(.3,))
    parser.add_argument('--minimal', action='store_true', help='Only the frozen Base20 versus .001 5x4 contrast')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == '__main__':
    main()
