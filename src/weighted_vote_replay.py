#!/usr/bin/env python3
"""Replay Tandem selection and exact positive-weight plurality on archived predictions."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


PUBLIC_CELLS = ('q7_countdown', 'q32_countdown', 'q7_gsm8k')
LOCAL_CELLS = ('a1_rte3b_n5000', 'a2_gsm3b_n500', 'a3_gsm1b_n5000', 'a4_gsm3b_n5000')
ANCHOR_ROOT = Path(__file__).resolve().parents[2] / 'runs_sync/sh_measured_anchors_v1'
TEAM_SIZES = (8, 10, 12, 20)
ETA, TAU, TANDEM_LAMBDA = 0.5, 16.0, 0.5
WEIGHT_TOTAL = 1_000_000


def vote(groups, correct, weights, tie_priority=None):
    """Columns are questions, -1 abstains, ties follow the fixed candidate priority."""
    if (groups.ndim != 2 or groups.shape != correct.shape or len(weights) != len(groups)
            or np.any(correct & (groups < 0)) or not np.issubdtype(weights.dtype, np.integer)
            or np.any(weights <= 0)):
        raise ValueError('Voting requires aligned arrays, valid labels, and positive integer weights')

    total = int(weights.sum())
    k, questions = groups.shape
    priority = np.arange(k) if tie_priority is None else np.argsort(tie_priority, kind='stable')
    full = np.full(questions, -1, dtype=int)
    stopped = full.copy()
    wins = np.zeros(questions, dtype=bool)
    calls = np.full(questions, k, dtype=int)
    for q, (answers, flags) in enumerate(zip(groups.T, correct.T)):
        totals = Counter()
        for answer, weight in zip(answers[priority], weights[priority]):
            if answer >= 0:
                totals[answer] += int(weight)
        if totals:
            full[q] = totals.most_common(1)[0][0]
            wins[q] = flags[priority[np.flatnonzero(answers[priority] == full[q])[0]]]

        prefix = Counter()
        remaining = total
        for used, (answer, weight) in enumerate(zip(answers, weights), start=1):
            remaining -= int(weight)
            if answer >= 0:
                prefix[answer] += int(weight)
            if not prefix:
                continue
            leaders = prefix.most_common(2)
            lead_answer, leader = leaders[0]
            runner_up = leaders[1][1] if len(leaders) > 1 else 0
            if leader > runner_up + remaining:
                stopped[q], calls[q] = lead_answer, used
                break
        else:
            if prefix:
                max_weight = max(prefix.values())
                stopped[q] = next(answer for answer in answers[priority]
                                  if answer >= 0 and prefix[answer] == max_weight)
    return {'winner': full, 'wins': wins, 'calls': calls, 'flips': int(np.count_nonzero(full != stopped))}


def support_weights(accuracy, kind):
    """Quantize one deployment voting rule; certification is exact in that rule."""
    n = len(accuracy)
    if kind == 'uniform':
        return np.ones(n, dtype=np.int64)
    if kind == 'softmax':
        active = np.exp(TAU * (accuracy - accuracy.max()))
    elif kind == 'rank':
        active = np.arange(n, 0, -1, dtype=float)  # caller sorts by support accuracy and rank
    else:
        raise ValueError(f'Unknown weights {kind}')
    scaled = WEIGHT_TOTAL * ((1 - ETA) / n + ETA * active / active.sum())
    weights = scaled.astype(np.int64)
    extra = WEIGHT_TOTAL - int(weights.sum())
    weights[np.argsort(-(scaled - weights), kind='stable')[:extra]] += 1
    if np.any(weights <= 0) or weights.sum() != WEIGHT_TOTAL:
        raise AssertionError('Quantized weights must be positive and sum to the fixed mass')
    return weights


def tandem_order(correct, k):
    error = (~correct).astype(np.int32)
    marginal = error.sum(axis=1)
    joint = error @ error.T
    chosen = [int(np.argmin(marginal))]
    running = joint[chosen[0]].copy()
    while len(chosen) < k:
        # This is the lambda=1/2 mean-loss objective times 2*|S|*Q.
        # Integer comparisons keep mathematically tied candidates tied.
        objective = len(chosen) * marginal + 2 * running
        objective[chosen] = np.iinfo(objective.dtype).max
        next_member = int(np.argmin(objective))
        chosen.append(next_member)
        running += joint[next_member]
    return np.array(chosen)


def canonical_groups(keys):
    groups = np.full((len(keys), len(keys[0])), -1, dtype=np.int32)
    for q, column in enumerate(zip(*keys)):
        ids = {}
        for i, key in enumerate(column):
            if key:
                groups[i, q] = ids.setdefault(key, len(ids))
    return groups


def public_cells(path, cells=PUBLIC_CELLS):
    with np.load(path, allow_pickle=False) as data:
        for cell in cells:
            prefix = f'cells.{cell}.'
            ids = data[prefix + 'top50_candidate_ids']
            selection_ids = data[prefix + 'candidate_ids']
            by_id = {int(candidate): i for i, candidate in enumerate(selection_ids)}
            support = data[prefix + 'selection_correct'][[by_id[int(candidate)] for candidate in ids]]
            correct = data[prefix + 'top50_correct']
            groups = data[prefix + 'top50_answer_group']
            yield cell, ids, support, groups, correct, {
                'pool': 'archived RandOpt top50 by original selection reward',
                'pool_size_before_archive_conditioning': len(selection_ids),
                'ranking': 'published selection reward order for Top-K, support correctness for Tandem/weights',
                'eval_split': 'published official test',
            }


def json_lines(path):
    with path.open() as file:
        for line in file:
            yield json.loads(line)


def local_cells():
    for cell in LOCAL_CELLS:
        run = ANCHOR_ROOT / cell
        stage = run / 'discovery/sh_e'
        roster = json.loads((stage / 'roster.json').read_text())
        survivors = [row for row in json_lines(stage / 'candidates.jsonl')
                     if len(row['flags']) == roster['Q']]
        if any(row['q_ids'] != roster['order'] or len(row['keys']) != roster['Q'] for row in survivors):
            raise ValueError(f'{cell}: Stage-3 question order mismatch')

        # Stage-3 outcomes cannot affect the earlier 16/64-question survivor roster.
        dev_end = 144
        early_end = int(roster['stages'][-2]['q_cum'])
        if not early_end <= dev_end < roster['Q']:
            raise ValueError(f'{cell}: Stage-3 holdout overlaps an earlier screening round')
        panel_rank = sorted(survivors, key=lambda row: (-sum(row['flags'][:dev_end]), row['index']))[:50]
        support = np.array([row['flags'][:dev_end] for row in panel_rank], dtype=bool)
        held_keys = canonical_groups([row['keys'][dev_end:] for row in panel_rank])
        held_correct = np.array([row['flags'][dev_end:] for row in panel_rank], dtype=bool) & (held_keys >= 0)
        yield cell + '.stage3_holdout', np.array([row['index'] for row in panel_rank]), support, held_keys, held_correct, {
            'pool': '50 highest dev scorers among sh_e Stage-3 survivors',
            'pool_size_before_archive_conditioning': len(survivors),
            'ranking': 'first 144 support questions, candidate id tie-break',
            'eval_split': 'last 56 Stage-3 questions, outside both ranking and screening round one/two',
        }

        test = {row['index']: row for row in json_lines(run / 'test/members.jsonl')}
        by_id = {row['index']: row for row in survivors}
        ids = np.array([row['index'] for row in roster['roster']])
        if len(ids) != 50 or len(set(ids)) != 50 or not set(ids) <= set(test):
            raise ValueError(f'{cell}: incomplete locked sh_e Top-50 archive')
        if any(test[i]['q_ids'] != test[ids[0]]['q_ids'] for i in ids):
            raise ValueError(f'{cell}: test question order mismatch')
        support = np.array([by_id[i]['flags'] for i in ids], dtype=bool)
        keys = canonical_groups([test[i]['keys'] for i in ids])
        correct = np.array([test[i]['flags'] for i in ids], dtype=bool) & (keys >= 0)
        yield cell + '.test', ids, support, keys, correct, {
            'pool': 'locked sh_e Top-50 with complete test answers',
            'pool_size_before_archive_conditioning': len(survivors),
            'ranking': 'original locked Stage-3 support rank',
            'eval_split': 'locked test',
        }


def report_cell(ids, support, groups, correct, metadata):
    result = dict(metadata, candidate_pool_size=len(ids), support_questions=support.shape[1],
                  eval_questions=correct.shape[1], k={})
    rng = np.random.default_rng(20261202)
    boot = rng.integers(0, correct.shape[1], size=(1500, correct.shape[1]))
    accuracy = support.mean(axis=1)
    tandem = tandem_order(support, max(TEAM_SIZES))
    for k in TEAM_SIZES:
        arms = {}
        for selection, roster in (('topk', np.arange(k)), ('tandem', tandem[:k])):
            for weighting in ('uniform', 'softmax', 'rank'):
                order = roster
                if weighting != 'uniform' or selection == 'tandem':
                    order = roster[np.lexsort((roster, -accuracy[roster]))]
                weights = support_weights(accuracy[order], weighting)
                weighted_order = np.argsort(-weights, kind='stable')
                order, weights = order[weighted_order], weights[weighted_order]
                evaluated = vote(groups[order], correct[order], weights, tie_priority=order)
                evaluated['coverage'] = correct[order].any(axis=0)
                evaluated['aggregation_loss'] = evaluated['coverage'] & ~evaluated['wins']
                if evaluated['flips']:
                    raise AssertionError('Found a flip relative to complete weighted plurality')
                if selection == 'topk' and weighting == 'uniform':
                    baseline = evaluated
                delta = evaluated['wins'].astype(float) - baseline['wins']
                floor = k // 2 + 1
                arms[selection + '_' + weighting] = {
                    'execution_candidate_ids': ids[order].tolist(),
                    'tie_order_candidate_ids': ids[np.sort(roster)].tolist(),
                    'weights': weights.tolist(),
                    'accuracy_pct': float(100 * evaluated['wins'].mean()),
                    'accuracy_delta_pp_vs_topk_uniform': float(100 * delta.mean()),
                    'coverage_delta_pp_vs_topk_uniform': float(100 * (evaluated['coverage'].mean() - baseline['coverage'].mean())),
                    'aggregation_loss_delta_pp_vs_topk_uniform': float(100 * (evaluated['aggregation_loss'].mean() - baseline['aggregation_loss'].mean())),
                    'question_bootstrap_delta_95_pp_fixed_rosters': (100 * np.quantile(delta[boot].mean(axis=1), [.025, .975])).tolist(),
                    'answer_changes_vs_topk_uniform': int(np.count_nonzero(evaluated['winner'] != baseline['winner'])),
                    'full_weighted_answer_flips': evaluated['flips'],
                    'mean_calls': float(evaluated['calls'].mean()),
                    'uniform_certificate_floor': floor,
                    'mean_below_uniform_floor': bool(evaluated['calls'].mean() < floor),
                    'earliest_possible_certificate_calls': int(np.searchsorted(np.cumsum(weights), weights.sum() // 2, side='right') + 1),
                    'questions_below_uniform_floor': int(np.count_nonzero(evaluated['calls'] < floor)),
                }
        result['k'][k] = arms
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scores', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    cells = {}
    for cell in (*public_cells(args.scores), *local_cells()):
        cells[cell[0]] = report_cell(*cell[1:])
    params = {'eta': ETA, 'tau': TAU, 'tandem_lambda': TANDEM_LAMBDA, 'integer_weight_total': WEIGHT_TOTAL,
              'public_sha256': hashlib.sha256(args.scores.read_bytes()).hexdigest(), 'cells': cells}
    args.out.write_text(json.dumps(params, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
