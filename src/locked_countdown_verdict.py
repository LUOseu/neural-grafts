#!/usr/bin/env python3
"""Recompute paired locked-test verdicts from complete ballot receipts."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np

from blackbox_archive import ballot_matrix, pairwise_error
from blackbox_factorial import paired, replay, rng_slot, ticket_path
from formal_discovery import atomic_json, digest, read_json
from phase3_two_wave import paired as exact_paired

N = 256


def optional(path):
    return read_json(path) if path.is_file() else None


def contrast(wins, reference):
    return paired(wins, reference) | {'exact_two_sided_p': exact_paired(
        {'rows': [{'q': q, 'correct': correct} for q, correct in enumerate(reference)]},
        {'rows': [{'q': q, 'correct': correct} for q, correct in enumerate(wins)]}
    )['paired_exact_two_sided_p']}


def read_serving(path):
    record = read_json(path)
    questions = record['questions']
    if [row['q'] for row in questions] != list(range(N)):
        raise ValueError(f'Invalid ordered locked panel: {path}')
    if record['vote_identity']['checked'] and record['vote_identity']['flips']:
        raise ValueError(f'Nonzero flip count: {path}')
    votes = ballot_matrix(record, N)
    flags = np.array([[row['correct'] for row in member] for member in votes], dtype=bool)
    wins = np.asarray([row['correct'] for row in questions], dtype=bool)
    coverage = flags.any(axis=0)
    return {'accuracy_pct': float(100 * wins.mean()), 'coverage_pct': float(100 * coverage.mean()),
            'aggregation_loss_pp': float(100 * (coverage & ~wins).mean()), 'temperature': record['temperature'],
            'k': record['k'], 'error': pairwise_error(flags), 'winner_correct': wins.tolist(),
            'exact_flips': record['vote_identity']['flips'], 'allocated_gpu_s': record['allocated_one_gpu_s'],
            'receipt_sha256': digest(path)}


def read_grid(folder, specs):
    cache, hashes, output = {}, {}, {}
    for spec in specs:
        keys = [(i, draw, spec['temperature']) for i, draw in spec['tickets']]
        paths = [ticket_path(folder, 'test', *key) for key in keys]
        if not all(path.is_file() for path in paths):
            continue
        for (i, draw, temp), path in zip(keys, paths):
            key = (i, draw, temp)
            if key not in cache:
                rows = [{field: row[field] for field in ('q','member','correct','tokens','answer')}
                        for row in read_json(path)['rows']]
                if len(rows) != N or any(row['member'] != rng_slot(i, draw) for row in rows):
                    raise ValueError(f'Unexpected ticket receipt {path}')
                cache[key], hashes[key] = rows, digest(path)
        flags = [[row['correct'] for row in cache[key]] for key in keys]
        output[spec['name']] = replay(spec, cache, N) | {'error': pairwise_error(flags),
            'ticket_sha256': {path.name: hashes[key] for key, path in zip(keys, paths)}}
    return output


def gate_checks(dual, grid, primary, matched):
    # Correct across the three predeclared routes. Within a route every required contrast must pass.
    routes = {}
    for family, rule in (('tandem', 'tandem_20x1'), ('top', 'top_20x1')):
        row = dual.get(family)
        if row is None or row.get('rule') != rule:
            continue
        control = matched.get(family)
        base20 = grid.get('base_1x20')
        live_base = row.get('versus_live_base_k50')
        if not (control and base20 and live_base):
            continue
        warm = control.get('warm', row)
        vs_greedy = contrast(warm['winner_correct'], control['greedy']['winner_correct'])
        vs_base20 = contrast(warm['winner_correct'], base20['winner_correct'])
        tests = {'base_k50': live_base,
                 'matched_roster_greedy': vs_greedy, 'base_1x20': vs_base20}
        routes[family] = {'rule': rule, 'temperature': row['temperature'], 'weight_rule': row['weight_rule'],
                          'tests': tests}
    if primary and primary in grid and 'base_1x20' in grid:
        endpoints = [row for row in grid.values() if row['experts'] == 20]
        if len(endpoints) == 6:
            row = grid[primary]
            strongest = max(endpoints, key=lambda r: r['accuracy_pct'])
            routes['interior'] = {'rule': primary, 'temperature': row['temperature'], 'weight_rule': 'uniform',
                'tests': {'base_k50': row['versus_archived_base_k50'], 'base_1x20': row['versus_base_1x20'],
                          'strongest_20x1': contrast(row['winner_correct'], strongest['winner_correct'])}}
    passing = []
    for route in routes.values():
        route['passes'] = all(c['accuracy_delta_pp'] > 0 and c['exact_two_sided_p'] <= .05 / 3
                              for c in route['tests'].values())
        if route['passes']:
            passing.append(route)
    return routes, max(passing, key=lambda route: route['tests']['base_k50']['accuracy_delta_pp'], default=None)


def summarize(root):
    sprint, formal = root/'method_sprint', root/'formal_seed2861'
    dual, grid = sprint/'a6000/dual_axis', sprint/'a6000/factorial_seed2861_independent'
    split = digest(formal/'split.json')
    ref = read_serving(formal/'serving/base_k50_batched.json')
    for folder in (dual, grid):
        marker = read_json(folder/'contract.json')
        if marker['split_sha256'] != split or marker['pool_sha256'] != digest(formal/'discovery.json'):
            raise ValueError('Lock split or frozen Stage-3 pool differs')
    selection = optional(dual/'locked_selection.json') or {}
    dual_rows, grid_rows = {}, read_grid(grid, read_json(grid/'contract.json')['rules'])
    for name, spec in {'base_k50_batched': {}, **selection}.items():
        path = dual/'test'/f'{name}.json'
        if path.is_file():
            row = read_serving(path)
            if spec:
                row['rule'] = f'{spec["roster"]}_{spec["experts"]}x{spec["repeats"]}'
                row['weight_rule'] = spec['weight_rule']
            dual_rows[name] = row
    live_ref = dual_rows.get('base_k50_batched')
    for row in [*dual_rows.values(), *grid_rows.values()]:
        row['versus_archived_base_k50'] = contrast(row['winner_correct'], ref['winner_correct'])
        if live_ref is not None:
            row['versus_live_base_k50'] = contrast(row['winner_correct'], live_ref['winner_correct'])
    if 'base_1x20' in grid_rows:
        for row in grid_rows.values():
            row['versus_base_1x20'] = contrast(row['winner_correct'], grid_rows['base_1x20']['winner_correct'])
            greedy = grid_rows.get(row['name']+'_greedy')
            if greedy is not None:
                row['versus_matched_greedy'] = contrast(row['winner_correct'], greedy['winner_correct'])
    spec_by_name = {spec['name']: spec for spec in read_json(grid/'contract.json')['rules']}
    matched = {}
    for label in ('tandem', 'top'):
        plan = selection.get(label)
        if not plan or plan['experts'] != 20 or plan['repeats'] != 1:
            continue
        rule = spec_by_name[f'{label}_20x1']
        if set(map(tuple, rule['tickets'])) != set(map(tuple, plan['tickets'])):
            raise ValueError(f'{label} locked and factorial rosters differ')
        # Use the exact frozen ballot order, draw temperature, and weights across the comparison.
        variants = [rule | {'name': 'greedy', 'tickets': plan['tickets'], 'temperature': 0.,
                            'weights': plan['weights'], 'tie_priority': np.argsort(plan['priority']).tolist()}]
        if rule['temperature'] == plan['temperature']:
            variants.append(variants[0] | {'name': 'warm', 'temperature': plan['temperature']})
        observed = read_grid(grid, variants)
        if len(observed) == len(variants):
            matched[label] = observed
    primary = (optional(grid/'selection.json') or {}).get('dev_selected_interior')
    routes, recipe = gate_checks(dual_rows, grid_rows, primary, matched)
    bayes = optional(sprint/'empirical_bayes_vote.json') or {}
    weights = {label: {name: row for name, row in bayes.get(label, {}).get('test_rosters', {}).items() if 'methods' in row}
               for label in ('dual_axis','factorial')}
    return {'updated_utc': datetime.now(timezone.utc).isoformat(), 'n': N, 'split_sha256': split, 'archive': ref,
            'dual_axis': dual_rows, 'factorial': grid_rows, 'temperature_controls': matched, 'weight_replays': weights,
            'factorial_dev_selected_interior': primary, 'replication_checks': routes, 'best_verified_recipe': recipe,
            'complete': len(dual_rows)==4 and len(grid_rows)==19 and len(weights['dual_axis'])==3
                        and len(weights['factorial'])==18}


def markdown(result):
    lines = ['# Countdown，256 题锁定集', '',
             '| 实验 | 配置 | T | 精度 % | 覆盖 % | 聚合损失 pp | 错误相关 | 对 Base K50 差值及 95% CI pp |',
             '|---|---|---:|---:|---:|---:|---:|---|']
    ref = result['archive']
    lines.append(f'| 归档 | Base K50 | {ref["temperature"]:.2f} | {ref["accuracy_pct"]:.2f} | {ref["coverage_pct"]:.2f} | {ref["aggregation_loss_pp"]:.2f} | {ref["error"]["mean_error_pearson"]:.3f} | — |')
    for label, count in (('dual_axis', 4), ('factorial', 19)):
        rows = result[label]
        if len(rows) < count:
            lines.append(f'| {label} | PENDING ({len(rows)}/{count}) | | | | | | |')
        for name, row in sorted(rows.items(), key=lambda pair: -pair[1]['accuracy_pct']):
            delta = row.get('versus_live_base_k50', row['versus_archived_base_k50'])
            lo, hi = delta['paired_bootstrap_95_pp']
            lines.append(f'| {label} | {name} | {row["temperature"]:.2f} | {row["accuracy_pct"]:.2f} |'
                         f' {row["coverage_pct"]:.2f} | {row["aggregation_loss_pp"]:.2f} |'
                         f' {row["error"]["mean_error_pearson"]:.3f} |'
                         f' {delta["accuracy_delta_pp"]:+.2f} [{lo:+.2f}, {hi:+.2f}] |')
    lines += ['', '有同卡 Base K50 回执时使用同卡版本。JSON 同时保留历史基线、Base 1×20 和同名单贪心对照。', '',
              '| 实验 | 配置 | η | 均匀精度 | 固定 softmax 精度 | EB 精度 | EB 平均调用 | EB 核验翻转 |',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    for label, rosters in result['weight_replays'].items():
        for name, roster in rosters.items():
            methods = roster['methods']
            lines.append(f'| {label} | {name} | {roster["estimate"]["eta"]:.4f} |'
                         f' {methods["uniform"]["accuracy_pct"]:.2f} | {methods["softmax"]["accuracy_pct"]:.2f} |'
                         f' {methods["eb"]["accuracy_pct"]:.2f} | {methods["eb"]["mean_decoded_calls"]:.2f} |'
                         f' {methods["eb"]["exact_flips"]} |')
    lines.append('')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent/'gpu_runs')
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    sprint = args.root/'method_sprint'
    output = sprint/'locked_countdown_verdict.json'
    while True:
        result = summarize(args.root)
        atomic_json(output, result)
        report = output.with_suffix('.md')
        temp = report.with_suffix('.md.tmp')
        temp.write_text(markdown(result))
        temp.replace(report)
        if (result['best_verified_recipe'] is not None or result['complete']) and not (sprint/'locked_replication_decision.json').is_file():
            atomic_json(sprint/'locked_replication_decision.json',
                        {'recipe': result['best_verified_recipe'], 'split_sha256': result['split_sha256'],
                         'verdict_sha256': digest(output)})
        if not args.watch or result['complete']:
            break
        time.sleep(60)


if __name__ == '__main__':
    main()
