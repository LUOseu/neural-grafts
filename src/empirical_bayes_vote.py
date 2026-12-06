#!/usr/bin/env python3
"""Replay positive empirical-Bayes voting on fixed, complete ballot matrices."""

import argparse
from pathlib import Path

import numpy as np

from blackbox_factorial import rng_slot, ticket_path
from dual_axis_tandem import stable_slot, weights_from_support
from formal_discovery import atomic_json, digest, read_json
from replay_sprint_ballots import cached_ballots
from weighted_vote_replay import (TEAM_SIZES, WEIGHT_TOTAL, canonical_groups, local_cells,
                                  public_cells, tandem_order, vote)


def estimate_shrinkage(support):
    """Estimate support-rate signal across unique experts using the binomial plug-in."""
    support = np.asarray(support, dtype=float)
    if support.ndim != 2 or min(support.shape) < 1 or not np.isin(support, [0., 1.]).all():
        raise ValueError('Expected a nonempty aligned binary expert-by-support-question matrix')
    rates = support.mean(axis=1)
    observed = float(np.var(rates))
    noise = float(np.mean(rates * (1 - rates)) / support.shape[1])
    signal = max(0., observed - noise)
    centered = support - support.mean(axis=0) - rates[:, None] + rates.mean()
    paired_noise = float(np.mean(centered**2) / (support.shape[1] - 1)) if support.shape[1] > 1 else None
    return {
        'unique_experts': support.shape[0], 'support_questions': support.shape[1],
        'prior_mean': float(rates.mean()), 'between_expert_variance': observed,
        'binomial_estimation_variance': noise, 'prior_signal_variance': signal,
        'paired_question_noise_diagnostic': paired_noise,
        'eta': signal / (signal + noise) if signal + noise > 0 else 0.,
    }


def _posterior_weights(rates, estimate):
    posterior = estimate['prior_mean'] + estimate['eta'] * (rates - estimate['prior_mean'])
    scale = float(posterior.max())
    if scale == 0.:
        return np.ones(len(posterior), dtype=np.int64)
    # Per-ticket integer quantization preserves equal reliability exactly, including ties.
    return np.maximum(1, np.rint(WEIGHT_TOTAL * posterior / scale).astype(np.int64))


def eb_weights(support):
    """Use selected unique experts to fit the shrinkage prior, returning positive integer masses."""
    estimate = estimate_shrinkage(support)
    return _posterior_weights(np.mean(support, axis=1), estimate)


def replay_ballots(pool, roster_support, groups, correct, priority, expert_ids=None):
    if expert_ids is None:
        expert_ids = np.arange(len(roster_support))
    roster_support = np.asarray(roster_support)
    _, first, back = np.unique(expert_ids, return_index=True, return_inverse=True)
    unique_support = roster_support[first]
    if not np.array_equal(roster_support, unique_support[back]):
        raise ValueError('Repeated tickets for one expert do not share the same support row')
    estimate = estimate_shrinkage(unique_support)
    full_pool = estimate_shrinkage(pool)
    accuracy = roster_support.mean(axis=1)
    weights = {
        'uniform': np.ones(len(groups), dtype=np.int64),
        **{rule: np.array(weights_from_support(accuracy, rule)) for rule in ('mild', 'softmax')},
        'eb': _posterior_weights(accuracy, estimate),
        'eb_pool_prior_sensitivity': _posterior_weights(accuracy, full_pool),
    }
    coverage = correct.any(axis=0)
    bootstrap = np.random.default_rng(20261203).integers(0, groups.shape[1], size=(1600, groups.shape[1]))
    methods = {}
    priority_rank = np.argsort(priority, kind='stable')
    for method, mass in weights.items():
        order = np.argsort(-mass, kind='stable')
        evaluated = vote(groups[order], correct[order], mass[order], tie_priority=priority_rank[order])
        if evaluated['flips']:
            raise ValueError(f'{method} stop altered the completed-plurality answer')
        if method == 'uniform':
            baseline = evaluated
        delta = evaluated['wins'].astype(float) - baseline['wins']
        call_delta = evaluated['calls'] - baseline['calls']
        methods[method] = {
            'weights_in_original_ballot_order': mass.tolist(),
            'execution_order': order.tolist(),
            'largest_vote_fraction': float(mass.max() / mass.sum()),
            'accuracy_pct': float(100 * evaluated['wins'].mean()),
            'coverage_pct': float(100 * coverage.mean()),
            'aggregation_loss_pp': float(100 * np.mean(coverage & ~evaluated['wins'])),
            'net_correct_vs_uniform': int(delta.sum()),
            'gained_correct': int(np.count_nonzero(delta > 0)),
            'lost_correct': int(np.count_nonzero(delta < 0)),
            'accuracy_delta_pp_vs_uniform': float(100 * delta.mean()),
            'paired_question_bootstrap_95_pp': (100 * np.quantile(delta[bootstrap].mean(axis=1), [.025, .975])).tolist(),
            'answer_changes_vs_uniform': int(np.count_nonzero(evaluated['winner'] != baseline['winner'])),
            'mean_decoded_calls': float(evaluated['calls'].mean()),
            'mean_call_delta_vs_uniform': float(call_delta.mean()),
            'uniform_certificate_floor': len(mass) // 2 + 1,
            'questions_decoded_below_uniform_floor': int(np.count_nonzero(evaluated['calls'] < len(mass) // 2 + 1)),
            'exact_flips': evaluated['flips'],
        }
    return {'evaluation_questions': groups.shape[1], 'total_tickets': len(groups), 'estimate': estimate,
            'pool_prior_sensitivity': full_pool, 'methods': methods}


def archive_cells(score_path):
    with np.load(score_path, allow_pickle=False) as data:
        cell_names = sorted(key.split('.')[1] for key in data.files if key.endswith('.top50_answer_group'))
    for name, ids, support, groups, correct, source in (*public_cells(score_path, cell_names), *local_cells()):
        tandem = tandem_order(support, max(TEAM_SIZES))
        rosters = {}
        for k in TEAM_SIZES:
            for label, chosen in (('tandem', np.sort(tandem[:k])), ('top', np.arange(k))):
                order = chosen[np.lexsort((chosen, -support[chosen].mean(axis=1)))] if label == 'tandem' else chosen
                replay = replay_ballots(support, support[order], groups[order], correct[order], np.argsort(order))
                rosters[f'{label}{k}'] = replay | {'candidate_ids_in_original_ballot_order': ids[order].tolist()}
        yield name, source | {'pool_size': len(ids), 'rosters': rosters}


def replay_receipt(pool, roster, receipt):
    ballots = cached_ballots(receipt)
    groups = canonical_groups([[row['answer'] for row in ticket] for ticket in ballots])
    correct = np.array([[row['correct'] for row in ticket] for ticket in ballots], dtype=bool)
    return replay_ballots(pool, pool[roster], groups, correct, np.asarray(receipt['fixed_tie_priority']), roster)


def replay_formal(run):
    pool_path = run / 'discovery.json'
    candidates = read_json(pool_path)['primary']['candidates']
    positions = {row['id']: index for index, row in enumerate(candidates)}
    support = np.asarray([row['correct'] for row in candidates], dtype=bool)
    results = {}
    for label in ('tandem10_uniform_exact', 'top10_uniform_exact'):
        path = run / 'serving' / f'{label}.json'
        receipt = read_json(path)
        roster = np.array([positions[key] for key in receipt['voter_ids']])
        result = replay_receipt(support, roster, receipt)
        if not np.isclose(result['methods']['uniform']['accuracy_pct'], receipt['accuracy_pct']):
            raise ValueError(f'Uniform ballot reconstruction differs from the recorded arm {path}')
        results[label] = result | {'receipt_sha256': digest(path), 'voter_ids': receipt['voter_ids']}
    return {'discovery_sha256': digest(pool_path), 'rosters': results}


def replay_dual(pool_source, run):
    contract = run / 'contract.json'
    if not contract.exists():
        return {'status': 'PENDING_CONTRACT', 'test_rosters': {}, 'dev_rosters': {}}
    if read_json(contract)['pool_sha256'] != digest(pool_source):
        raise ValueError('Dual-axis contract references a different frozen pool')
    pool = read_json(pool_source)['primary']['candidates']
    support = np.array([row['correct'] for row in pool], dtype=bool)
    selection_path = run / 'locked_selection.json'
    test_available, dev_available = {}, {}
    if not selection_path.exists():
        return {'status': 'PENDING_LOCKED_SELECTION', 'completed_dev_ballot_receipts': len(list((run / 'dev').glob('*.json'))),
                'test_rosters': test_available, 'dev_rosters': dev_available}
    for name, policy in read_json(selection_path).items():
        roster = np.array([candidate for candidate, _ in policy['tickets']])
        path = run / 'test' / f'{name}.json'
        if path.exists():
            receipt = read_json(path)
            if receipt['voter_ids'] != [stable_slot(ticket) for ticket in policy['tickets']]:
                raise ValueError(f'Locked tickets differ from full test receipt {path}')
            test_available[name] = replay_receipt(support, roster, receipt) | {'receipt_sha256': digest(path)}
        else:
            test_available[name] = {'status': 'PENDING_FULL_TEST_BALLOTS'}
        temp = policy['temperature']
        paths = [run / 'dev' / f'candidate{candidate}_draw{draw}_t{temp:g}.json' for candidate, draw in policy['tickets']]
        if all(path.exists() for path in paths):
            ballots = [sorted(read_json(path)['rows'], key=lambda row: row['q']) for path in paths]
            questions = list(range(len(ballots[0])))
            if any([row['q'] for row in rows] != questions or any(row['member'] != stable_slot(ticket) for row in rows)
                   for rows, ticket in zip(ballots, policy['tickets'])):
                raise ValueError(f'Incomplete or mismatched dev ballot matrix for {name}')
            groups = canonical_groups([[row['answer'] for row in ticket] for ticket in ballots])
            correct = np.array([[row['correct'] for row in ticket] for ticket in ballots], dtype=bool)
            dev_available[name] = replay_ballots(support, support[roster], groups, correct, policy['priority'], roster)
    return {'status': 'COMPLETE' if all('methods' in row for row in test_available.values()) else 'TEST_PENDING',
            'selection_sha256': digest(selection_path), 'test_rosters': test_available, 'dev_rosters': dev_available}



def replay_factorial(pool_source, run):
    contract_path = run / 'contract.json'
    if not contract_path.exists():
        return {'status': 'PENDING_CONTRACT', 'test_rosters': {}, 'dev_rosters': {}}
    contract = read_json(contract_path)
    if contract['pool_sha256'] != digest(pool_source):
        raise ValueError('Factorial contract references a different frozen pool')
    pool = np.asarray([row['correct'] for row in read_json(pool_source)['primary']['candidates']], dtype=bool)
    results = {}
    for panel in ('dev', 'test'):
        cells, cache = {}, {}
        for policy in contract['rules']:
            tickets = policy['tickets']
            roster = np.asarray([candidate for candidate, _ in tickets])
            if np.any(roster < 0):
                continue  # The single frozen base has no Stage-3 candidate support row.
            paths = [ticket_path(run, panel, candidate, draw, policy['temperature']) for candidate, draw in tickets]
            if not all(path.is_file() for path in paths):
                cells[policy['name']] = {'status': 'PENDING_BALLOTS'}
                continue
            ballots = []
            for path in paths:
                if path not in cache:
                    rows = read_json(path)['rows']
                    cache[path] = [(row['q'], row['member'], row['answer'], row['correct']) for row in rows]
                ballots.append(cache[path])
            questions = list(range(len(ballots[0])))
            if any([q for q, _, _, _ in rows] != questions or any(slot != rng_slot(*ticket) for _, slot, _, _ in rows)
                   for rows, ticket in zip(ballots, tickets)):
                raise ValueError(f'Invalid factorial receipt for {policy["name"]} / {panel}')
            groups = canonical_groups([[answer for _, _, answer, _ in rows] for rows in ballots])
            correct = np.array([[flag for _, _, _, flag in rows] for rows in ballots], dtype=bool)
            cells[policy['name']] = replay_ballots(pool, pool[roster], groups, correct, np.arange(len(roster)), roster)
        results[f'{panel}_rosters'] = cells
    complete = all('methods' in row for panel in results.values() for row in panel.values())
    return {'status': 'COMPLETE' if complete else 'PENDING_BALLOTS', 'contract_sha256': digest(contract_path), **results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--score-data', required=True, type=Path)
    parser.add_argument('--runs', required=True, nargs='+', type=Path)
    parser.add_argument('--dual-axis', type=Path)
    parser.add_argument('--factorial', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    archives = dict(archive_cells(args.score_data))
    dense = {run.name: replay_formal(run) for run in args.runs}
    pool_source = args.runs[0] / 'discovery.json'
    dual = replay_dual(pool_source, args.dual_axis) if args.dual_axis else None
    factorial = replay_factorial(pool_source, args.factorial) if args.factorial else None
    results = [roster for cell in [*archives.values(), *dense.values()] for roster in cell['rosters'].values()]
    for pending in (dual, factorial):
        if pending:
            results += [row for panel in ('test_rosters', 'dev_rosters') for row in pending[panel].values() if 'methods' in row]
    atomic_json(args.out, {
        'protocol': {'estimate': 'method of moments with population variance and mean Bernoulli plug-in noise / D',
                     'primary_prior': 'fitted to the selected unique experts before viewing evaluation ballots',
                     'sensitivity': 'shrinkage fitted to full available archived pool, same voting rosters',
                     'mapping': 'shrunk reliability is positive integer vote mass by quantization relative to the maximum posterior; equal reliabilities have exactly equal mass',
                     'ties': 'fixed original priority independent of execution ordering or weight',
                     'scope': 'CPU serial certificate evaluation on identical complete ballots; no GPU latency extrapolation',
                     'public_archive_sha256': digest(args.score_data)},
        'archived_cell_count': len(archives), 'rosters_and_panel_checks': len(results),
        'total_question_method_checks': sum(row['evaluation_questions'] * len(row['methods']) for row in results),
        'total_exact_flips': sum(method['exact_flips'] for row in results for method in row['methods'].values()),
        'archives': archives, 'dense_formal': dense, 'dual_axis': dual, 'factorial': factorial,
    })


if __name__ == '__main__':
    main()
