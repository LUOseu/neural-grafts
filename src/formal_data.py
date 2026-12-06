#!/usr/bin/env python3
"""Freeze a Countdown panel from the source and row IDs pinned by Asilis et al."""

import argparse
from decimal import Decimal
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


UPSTREAM = ('https://raw.githubusercontent.com/VsonicV/es-fine-tuning-paper/'
            'a644917e71ff170a408305a668b31274067f760e/archive/countdown/data/countdown.json')
UPSTREAM_SHA256 = 'f1b5c5865d9f4bc517991740175f14f6869a2f8e4b00f8602f4655fdc6ccd8ba'
PUBLISHED_CONFIG = ('https://github.com/asil012/RevisitingNeuralThickets/blob/'
                    'ea5b062beaf2298468eb07537f0d6b84e28b98ce/configs/experiments.yaml')
LOCAL_HISTORY = Path(__file__).resolve().parents[2] / 'data/countdown'
HISTORICAL_FILES = ('cd_tradeoff_test.json', 'countdown_v2.json', 'countdown_v3.json', 'countdown_v4_clean.json')


def signature(row):
    return tuple(sorted(row['numbers'])), Decimal(str(row['target']))


def order(puzzles, seed, bank):
    def digest(row):
        return hashlib.sha256(f'{seed}:{bank}:{row["source_row_id"]}'.encode('ascii')).digest()

    return sorted(puzzles, key=digest)


def normalized(row, source_id):
    if int(row['id']) != source_id or not row['numbers'] or any(type(n) is not int for n in row['numbers']):
        raise ValueError(f'Unexpected Countdown row schema at {source_id}')
    spelling = str(row['target'])
    target = int(spelling) if spelling.lstrip('-').isdigit() else spelling
    return {'source_row_id': source_id, 'numbers': row['numbers'], 'target': target}


def make_split(raw, history, seed, support_size, dev_size, test_size):
    digest = hashlib.sha256(raw).hexdigest()
    if digest != UPSTREAM_SHA256:
        raise ValueError(f'Upstream Countdown SHA256 mismatch: {digest}')
    rows = json.loads(raw)
    if len(rows) != 2200:
        raise ValueError('Unexpected upstream dataset size')
    selection = [normalized(rows[i], i) for i in range(200)]
    published_test = [normalized(rows[i], i) for i in range(200, 1600)]
    selection_signatures = set(map(signature, selection))
    test_signatures = set(map(signature, published_test))
    if len(selection_signatures) != 200 or len(test_signatures) != 1400 or selection_signatures & test_signatures:
        raise ValueError('Unexpected duplicate or overlapping public Countdown banks')

    historical_signatures = set()
    audits = {}
    for filename in HISTORICAL_FILES:
        raw_history = (history / filename).read_bytes()
        rows_history = json.loads(raw_history)
        signatures = set(map(signature, rows_history))
        historical_signatures.update(signatures)
        audits[filename] = {
            'rows': len(rows_history), 'unique_signatures': len(signatures),
            'source_sha256': hashlib.sha256(raw_history).hexdigest(),
            'overlap_with_public_selection': len(signatures & selection_signatures),
            'overlap_with_public_test': len(signatures & test_signatures),
        }

    discovery_bank = [row for row in selection if signature(row) not in historical_signatures]
    test_bank = [row for row in published_test if signature(row) not in historical_signatures]
    if (min(support_size, dev_size, test_size) < 1 or len(discovery_bank) < support_size + dev_size
            or len(test_bank) < test_size):
        raise ValueError('Requested formal split does not fit audited banks')

    discovery = order(discovery_bank, seed, 'selection')
    split = {
        'support': discovery[:support_size],
        'dev': discovery[support_size:support_size + dev_size],
        'test': order(test_bank, seed, 'test')[:test_size],
    }
    signatures = [signature(row) for subset in split.values() for row in subset]
    if len(signatures) != len(set(signatures)) or set(signatures) & historical_signatures:
        raise AssertionError('Duplicate or previously used local prompt in locked split')
    split['provenance'] = {
        'upstream': UPSTREAM,
        'upstream_sha256': digest,
        'published_asilis_config': PUBLISHED_CONFIG,
        'upstream_rows': len(rows),
        'published_selection_source_id_range_half_open': [0, 200],
        'published_test_source_id_range_half_open': [200, 1600],
        'published_test_questions': len(published_test),
        'published_test_noninteger_targets': sum(Decimal(row['target']) % 1 != 0 for row in published_test),
        'target_encoding': 'Integer spellings are JSON integers; decimal spellings are verbatim source strings to preserve prompt and numeric scoring.',
        'eligible_selection_questions': len(discovery_bank),
        'eligible_test_questions': len(test_bank),
        'seed': seed,
        'selection_rule': 'Sort each public bank by SHA-256 of seed:bank:source_row_id; take support/dev from selection and test from test.',
        'deduplication': 'Canonical sorted multiset of input numbers plus target, independent of display order.',
        'historical_local_data_audit': audits,
        'input_overlap_count': 0,
        'external_test_reuse': 'This test subset is aligned to the same public benchmark used in the prior Asilis archive diagnostics. Formal 7B runtime and population are new; the test questions are not external fresh tasks relative to those diagnostics.',
    }
    return split


@lru_cache(maxsize=None)
def attainable(numbers):
    """Results from using each input once with the four prompt-specified binary operators."""
    if len(numbers) == 1:
        return {Fraction(numbers[0])}
    results = set()
    # Fix the last input to the right side to avoid enumerating the mirror
    # partition twice. Both orders are explicitly handled for subtraction/division.
    for mask in range(1, 1 << (len(numbers) - 1)):
        left = tuple(value for i, value in enumerate(numbers) if mask & (1 << i))
        right = tuple(value for i, value in enumerate(numbers) if not mask & (1 << i))
        for a in attainable(left):
            for b in attainable(right):
                results.update((a + b, a * b, a - b, b - a))
                if a:
                    results.add(b / a)
                if b:
                    results.add(a / b)
    return results


def content_audit(split, serialized, score_data):
    out = {
        'split_sha256': hashlib.sha256(serialized.encode()).hexdigest(),
        'scope': 'All inputs exactly once, binary +, -, *, /. Exact rational evaluation with absolute target tolerance < 1e-5. Rows retained in the locked split.',
        'noninteger_target_qids': {},
        'binary_unsolved_qids': {},
    }
    for key in ('support', 'dev', 'test'):
        rows = split[key]
        out['noninteger_target_qids'][key] = [row['source_row_id'] for row in rows
                                             if Decimal(row['target']) % 1]
        out['binary_unsolved_qids'][key] = []
        for row in rows:
            goal = Fraction(row['target'])
            if not any(abs(result - goal) < Fraction(1, 100000)
                       for result in attainable(tuple(sorted(row['numbers'])))):
                out['binary_unsolved_qids'][key].append(row['source_row_id'])
    if score_data:
        import numpy as np

        with np.load(score_data, allow_pickle=False) as archive:
            prefix = 'cells.q7_countdown.'
            asilis_selection = archive[prefix + 'selection_qids'].tolist()
            asilis_test = archive[prefix + 'test_qids'].tolist()
        if asilis_selection != list(range(200)) or asilis_test != list(range(200, 1600)):
            raise ValueError('Qwen7 Countdown outcome-archive row IDs differ from the pinned split contract')
        out['published_qwen7_score_archive_sha256'] = hashlib.sha256(score_data.read_bytes()).hexdigest()
        out['published_qwen7_score_archive_exact_row_ranges'] = True
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream-json', type=Path, help='Read an already downloaded byte-identical upstream file')
    parser.add_argument('--history-dir', type=Path, default=LOCAL_HISTORY)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=2861)
    parser.add_argument('--support-size', type=int, default=120)
    parser.add_argument('--dev-size', type=int, default=64)
    parser.add_argument('--test-size', type=int, default=256)
    parser.add_argument('--audit-out', type=Path, help='Write a separate arithmetic/row-ID audit without changing the split')
    parser.add_argument('--score-data', type=Path, help='Verify public Qwen7 question IDs from the Asilis NPZ archive')
    args = parser.parse_args()
    if args.upstream_json is None:
        with urlopen(UPSTREAM, timeout=60) as response:
            raw = response.read()
    else:
        raw = args.upstream_json.read_bytes()
    split = make_split(raw, args.history_dir, args.seed, args.support_size, args.dev_size, args.test_size)
    content = json.dumps(split, indent=2) + '\n'
    audit = content_audit(split, content, args.score_data) if args.audit_out else None
    with args.out.open('x') as output:
        output.write(content)
    if args.audit_out:
        with args.audit_out.open('x') as output:
            output.write(json.dumps(audit, indent=2) + '\n')


if __name__ == '__main__':
    main()
