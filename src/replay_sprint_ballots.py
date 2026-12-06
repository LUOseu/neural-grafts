#!/usr/bin/env python3
"""Diagnose weighting and wave granularity on the already released dense ballots."""

import argparse
from pathlib import Path

import numpy as np

from dual_axis_tandem import replay, weights_from_support
from formal_discovery import atomic_json, digest, read_json


def cached_ballots(receipt):
    k = receipt['k']
    by_slot = [[] for _ in range(k)]
    for row in receipt['decoded_rows'] + receipt['vote_identity']['audit_rows']:
        by_slot[row['member']].append(row)
    question_ids = list(range(len(receipt['questions'])))
    for rows in by_slot:
        rows.sort(key=lambda row: row['q'])
        if [row['q'] for row in rows] != question_ids:
            raise ValueError('Archived full ballot matrix is incomplete')
    return by_slot


def diagnostic(run):
    pool = {row['id']: row for row in read_json(run / 'discovery.json')['primary']['candidates']}
    source = run / 'serving/tandem10_uniform_exact.json'
    receipt = read_json(source)
    without_stop = cached_ballots(receipt)
    k = receipt['k']
    scores = [np.mean(pool[key]['correct']) for key in receipt['voter_ids']]
    cache = {((index, 0), 0.): rows for index, rows in enumerate(without_stop)}
    cells = []
    for rule in ('uniform', 'mild', 'softmax'):
        weights = weights_from_support(scores, rule)
        order = sorted(range(k), key=lambda slot: -weights[slot])
        policy = {'weights': [weights[s] for s in order], 'priority': [order.index(s) for s in receipt['fixed_tie_priority']],
                  'tickets': [(s, 0) for s in order], 'temperature': 0.}
        for label, sizes in (
            ('serial', [1] * k), ('2x5', [2] * 5), ('5+5', [5, 5]), ('6+4', [6, 4]),
            ('6+2+2', [6, 2, 2]), ('8+2', [8, 2]),
        ):
            cells.append({'rule': rule, 'schedule': label, **replay(policy, cache, sizes)})
    return {'source': str(source), 'source_sha256': digest(source), 'roster': receipt['voter_ids'], 'cells': cells}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    atomic_json(args.out, {'scope': 'post-hoc archived locked-test diagnosis; not used for policy tuning or GPU estimates',
                           'runs': [diagnostic(path) for path in args.runs]})


if __name__ == '__main__':
    main()
