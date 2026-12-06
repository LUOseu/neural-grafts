#!/usr/bin/env python3
"""Project the archived K50 features through frozen readers, with no model calls or fitting."""

import argparse
from pathlib import Path

import numpy as np

from contrastive_campaign import load_site
from contrastive_spectral import Probe
from formal_discovery import atomic_json, digest, read_json


def read_panel(source, panel, n, k, batch, features=False):
    rows, files, hashes = [], [], {}
    for start in range(0, n * k, batch):
        stem = f'{start:06d}'
        path = source / 'ballots' / f'probe_{panel}' / f'{stem}.json'
        trace = source / 'hidden_features' / f'probe_{panel}' / f'{stem}.npz'
        receipt = read_json(path)
        block = receipt['rows']
        if [(row['member'], row['q']) for row in block] != [(i // n, i % n) for i in range(start, start + batch)]:
            raise ValueError(f'Unexpected receipt coordinates at {path}')
        if features and digest(trace) != receipt['feature_sha256']:
            raise ValueError(f'Feature hash changed at {trace}')
        hashes[stem] = {'ballots': digest(path), 'hidden_features': receipt['feature_sha256']}
        rows.extend(block)
        files.append({'features': trace})
    return rows, files, hashes


def export(source):
    contract = read_json(source / 'contract.json')
    readers = read_json(source / 'probes_frozen.json')
    if (contract['generation']['task'], contract['support_draws'], contract['test_draws'], contract['batch']) != ('countdown', 8, 50, 16):
        raise ValueError('Expected the archived full K50 Countdown capture')
    rows, files, test_hashes = read_panel(source, 'test', 256, 50, contract['batch'], features=True)
    support, _, support_hashes = read_panel(source, 'support', 120, 8, contract['batch'])
    scores, probe_hashes = {}, {}
    for name, spec in readers['selected'].items():
        metadata = spec['model']
        path = source / f'probe_{name}.npz'
        probe_hashes[name] = digest(path)
        with np.load(path, allow_pickle=False) as archive:
            model = Probe(spec['kind'], spec['ridge'], spec['rank'], archive['direction'], archive['feature_center'],
                          float(archive['location']), float(archive['scale']), metadata['n_mixed_questions'],
                          metadata['valid_features'], metadata['ridge_absolute'])
            if not np.allclose([model.location, model.scale], [metadata['score_location'], metadata['score_scale']], rtol=0, atol=0):
                raise ValueError(f'Frozen probe sidecar differs at {path}')
        scores[name] = model.predict(load_site(spec['site'], rows, files)).tolist()
    confidence = readers['simple_confidence']
    support_values = np.asarray([row['self_certainty'] for row in support])
    if not np.allclose([support_values.mean(), support_values.std()], [confidence['mean'], confidence['scale']], rtol=1e-12):
        raise ValueError('Support-only certainty moments do not reproduce the frozen configuration')
    compact = [{name: row[name] for name in ('q', 'member', 'answer', 'correct', 'tokens', 'self_certainty', 'mean_logprob')}
               | {name: values[i] for name, values in scores.items()} for i, row in enumerate(rows)]
    return {'status': 'COMPLETE', 'rows': compact, 'contract_sha256': digest(source / 'contract.json'),
            'frozen_readers_sha256': digest(source / 'probes_frozen.json'), 'reader_state_sha256': probe_hashes,
            'spectral_summary_sha256': digest(source / 'spectral_summary.json'),
            'receipt_sha256': {'test': test_hashes, 'support': support_hashes},
            'support_calibration_verified': {'ballots': len(support), 'mean': float(support_values.mean()),
                                             'std': float(support_values.std())},
            'export_source_sha256': digest(__file__)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    atomic_json(args.out, export(args.source))


if __name__ == '__main__':
    main()
