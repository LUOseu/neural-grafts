#!/usr/bin/env python3
"""Diagnose error dependence and repeated wrong answers at matched voting budgets."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from weighted_vote_replay import PUBLIC_CELLS


KS = (8, 10, 12, 20, 50)


def error_dependence(errors):
    k = len(errors)
    centered = errors.astype(float) - errors.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(centered, axis=1)
    defined = norm > 0
    standardized = centered[defined] / norm[defined, None]
    corr = np.einsum('iq,jq->ij', standardized, standardized, optimize=False)
    pairs = corr[np.triu_indices(len(corr), 1)]
    if not len(pairs):
        raise ValueError('No pair has nonconstant error traces')
    rho = float(pairs.mean())
    inflation = 1 + (k - 1) * rho
    # Exchangeable approximation based on mean pairwise Pearson correlation.
    return rho, k / inflation if inflation > 1e-12 else None, len(pairs)


def wrong_answer_stats(groups, correct):
    bad = (groups >= 0) & ~correct
    wrong_per_item = bad.sum(axis=0)
    maximum = np.zeros(groups.shape[1], dtype=int)
    collisions = maximum.copy()
    plurality_win = np.zeros(groups.shape[1], dtype=bool)
    for q, answers in enumerate(groups.T):
        counts = Counter(answers[bad[:, q]])
        maximum[q] = max(counts.values(), default=0)
        collisions[q] = sum(count * (count - 1) for count in counts.values())
        vote_counts = Counter(answers[answers >= 0])
        if vote_counts:
            winner = vote_counts.most_common(1)[0][0]
            plurality_win[q] = correct[np.flatnonzero(answers == winner)[0], q]
    return {
        'top_wrong_mass_all_calls': maximum / len(groups),
        'top_wrong_share_wrong_calls': np.divide(maximum, wrong_per_item, out=np.zeros_like(maximum, dtype=float),
                                                where=wrong_per_item > 0),
        'valid_wrong_rate': bad.mean(axis=0),
        'abstention_rate': (groups < 0).mean(axis=0),
        'wrong_count': wrong_per_item,
        'same_wrong_pairs': collisions,
        'both_wrong_pairs': wrong_per_item * (wrong_per_item - 1),
        'win': plurality_win,
    }


def metrics(groups, correct):
    error = ~correct  # invalid answers are counted as individual errors
    rho, neff, pair_count = error_dependence(error)
    details = wrong_answer_stats(groups, correct)
    wrong_pair_count = int(details['both_wrong_pairs'].sum())
    has_wrong = details['wrong_count'] > 0
    coverage = correct.any(axis=0)
    loss = coverage & ~details['win']
    summary = {
        'error_rate': float(error.mean()),
        'error_pearson_rho': rho,
        'kish_n_eff_exchangeable': neff,
        'nonconstant_pair_count': pair_count,
        'top_wrong_mass_all_calls': float(details['top_wrong_mass_all_calls'].mean()),
        'top_wrong_share_wrong_calls_given_any_wrong': float(details['top_wrong_share_wrong_calls'][has_wrong].mean()),
        'same_wrong_given_both_valid_wrong': float(details['same_wrong_pairs'].sum() / wrong_pair_count),
        'valid_wrong_rate': float(details['valid_wrong_rate'].mean()),
        'abstention_rate': float(details['abstention_rate'].mean()),
        'coverage': float(coverage.mean()),
        'vote_accuracy': float(details['win'].mean()),
        'aggregation_loss': float(loss.mean()),
    }
    return summary, details | {'loss': loss.astype(float), 'win': details['win'].astype(float)}


def compare(first, bases, boot):
    ran, ran_q = first
    base, base_q = zip(*bases)
    means = {key: float(np.mean([row[key] for row in base])) for key in ran}
    delta = {key: ran[key] - means[key] for key in ran}
    intervals = {}
    for key in ('top_wrong_mass_all_calls', 'loss', 'win'):
        paired = ran_q[key] - np.mean([row[key] for row in base_q], axis=0)
        intervals[key] = np.quantile(paired[boot].mean(axis=1), [.025, .975]).tolist()
    # Match the question and the anchor rollout order for which both rosters
    # have enough wrong answers for repetition to be defined.
    eligible = np.array([(ran_q['wrong_count'] >= 2) & (row['wrong_count'] >= 2) for row in base_q])
    difference = ran_q['top_wrong_share_wrong_calls'] - np.array([row['top_wrong_share_wrong_calls'] for row in base_q])
    sum_by_question = (eligible * difference).sum(axis=0)
    count_by_question = eligible.sum(axis=0)
    boot_counts = count_by_question[boot].sum(axis=1)
    conditional = sum_by_question[boot].sum(axis=1)[boot_counts > 0] / boot_counts[boot_counts > 0]
    base_wrong = np.array([row['valid_wrong_rate'] for row in base_q])
    base_share = np.array([row['top_wrong_share_wrong_calls'] for row in base_q])
    both_wrong = (ran_q['valid_wrong_rate'] > 0) & (base_wrong > 0)
    # Symmetric exact product decomposition on common support. If either side
    # has no wrong votes, attribute its entire difference to wrong-vote presence.
    frequency_effect = np.where(both_wrong, (ran_q['valid_wrong_rate'] - base_wrong)
                                * (ran_q['top_wrong_share_wrong_calls'] + base_share) / 2, 0).mean()
    concentration_effect = np.where(both_wrong, difference
                                    * (ran_q['valid_wrong_rate'] + base_wrong) / 2, 0).mean()
    mass_difference = ran_q['top_wrong_mass_all_calls'] - np.array([row['top_wrong_mass_all_calls'] for row in base_q])
    presence_effect = np.where(both_wrong, 0, mass_difference).mean()
    if not np.isclose(frequency_effect + concentration_effect + presence_effect, mass_difference.mean()):
        raise AssertionError('Wrong-mass product decomposition did not close')
    return {'randopt': ran, 'base_mean': means, 'randopt_minus_base': delta,
            'base_order_range_error_rho': [min(r['error_pearson_rho'] for r in base),
                                           max(r['error_pearson_rho'] for r in base)],
            'question_bootstrap_delta_95_fixed_rosters': intervals,
            'top_wrong_mass_delta_decomposition': {
                'valid_wrong_rate_on_common_support': float(frequency_effect),
                'wrong_answer_concentration_on_common_support': float(concentration_effect),
                'wrong_vote_presence_elsewhere': float(presence_effect),
            },
            'matched_at_least_two_valid_wrong': {
                'question_order_pairs': int(eligible.sum()),
                'fraction_of_question_order_pairs': float(eligible.mean()),
                'top_wrong_share_delta': float(difference[eligible].mean()),
                'question_bootstrap_95': np.quantile(conditional, [.025, .975]).tolist(),
            }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scores', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    cells = {}
    with np.load(args.scores, allow_pickle=False) as data:
        for cell in PUBLIC_CELLS:
            prefix = 'cells.' + cell + '.'
            rand_groups, rand_correct = [data[prefix + key] for key in ('top50_answer_group', 'top50_correct')]
            base_groups, base_correct = [data[prefix + key] for key in ('anchor_answer_group', 'anchor_correct')]
            base_orders = data[prefix + 'anchor_orders']
            if not (np.array_equal(rand_groups >= 0, data[prefix + 'top50_valid'])
                    and np.array_equal(base_groups >= 0, data[prefix + 'anchor_valid'])):
                raise ValueError(f'{cell}: archived answer-group abstentions do not match validity flags')
            questions = rand_correct.shape[1]
            boot = np.random.default_rng(20261202).integers(0, questions, size=(1500, questions))
            values = {}
            for k in KS:
                rand = metrics(rand_groups[:k], rand_correct[:k])
                bases = [metrics(base_groups[order[:k]], base_correct[order[:k]]) for order in base_orders]
                values[k] = compare(rand, bases, boot)
            cells[cell] = {'questions': questions, 'base_voter_orders': len(base_orders), 'k': values}
    result = {'public_sha256': hashlib.sha256(args.scores.read_bytes()).hexdigest(),
              'error_definition': 'one minus correctness, including abstentions',
              'cells': cells}
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
