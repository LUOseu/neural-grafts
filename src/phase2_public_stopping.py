#!/usr/bin/env python3
"""Measure fixed AC/ESC policies on the public base TT-MV answer archive."""

import argparse
from pathlib import Path

import numpy as np

from formal_discovery import atomic_json, digest
from phase2_stopping import PAPER_DEFAULTS, REFERENCES, Policy, replay


def public_replay(archive):
    totals = {}
    with np.load(archive, allow_pickle=False) as data:
        for task in ('q7_countdown', 'q7_gsm8k'):
            prefix = f'cells.{task}.'
            group = data[prefix + 'anchor_answer_group']
            correct = data[prefix + 'anchor_correct']
            orders = data[prefix + 'anchor_orders']
            totals[task] = {}
            for k in (10, 50):
                scores = {method: [] for method in PAPER_DEFAULTS}
                for order in orders:
                    ballots = [[{'answer': '' if group[row, q] < 0 else int(group[row, q]),
                                 'correct': bool(correct[row, q] and group[row, q] >= 0),
                                 # Archive contains group IDs only. Token values are never exported.
                                 'tokens': 0, 'prompt_tokens': 0} for row in order[:k]]
                               for q in range(group.shape[1])]
                    for name, (tau, block) in PAPER_DEFAULTS.items():
                        report = replay(ballots, Policy(name, tau, block))
                        scores[name].append({key: report[key] for key in ('accuracy_pct', 'full_accuracy_pct',
                                                    'accuracy_delta_vs_full_pp', 'mean_calls', 'answer_disagreements_vs_full')})
                totals[task][k] = {name: {'by_order': estimates,
                                          'mean': {key: float(np.mean([e[key] for e in estimates]))
                                                   for key in estimates[0]}}
                                    for name, estimates in scores.items()}
    return {'archive_sha256': digest(archive), 'references': REFERENCES, 'fixed_default_parameters': PAPER_DEFAULTS,
            'scope': 'external archived base stochastic votes; no tuning and no timing or token measurement', 'results': totals}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--score-data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    atomic_json(args.out, public_replay(args.score_data))
