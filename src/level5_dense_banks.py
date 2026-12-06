#!/usr/bin/env python3
"""Preserve V4 slot and parity partition while densifying pre-answer positions."""

from collections import Counter
from itertools import takewhile

import numpy as np

from level5_dev_v4 import BANKS, SEED, bank_sha256, bank_signatures


DEFAULT_POSITIONS = 32


def stratified_positions(available, count, rng):
    """Choose one offset uniformly per contiguous bin across the trajectory."""
    size = len(available)
    if not 0 <= count <= size:
        raise ValueError('Invalid stratified prefix allocation')
    if size == count:
        return list(available)
    return [available[int(rng.integers(i * size // count, (i + 1) * size // count))]
            for i in range(count)]


def allocate_positions(rows, parity, total, q, seed, *, adjacent_pairs=False):
    first, second = rows
    # Two exact same-question prefix signatures coincide iff their length is
    # within the two continuations' shared prefix.
    common = sum(1 for _ in takewhile(lambda pair: pair[0] == pair[1],
                                      zip(first['token_ids'], second['token_ids'])))
    candidates, nonmarked = [], 0
    for row in rows:
        ids = row['token_ids']
        marker = row['outcomes']['2048']['pre_boxed_step']
        if marker is not None and not 0 <= marker <= len(ids):
            raise ValueError(f'Invalid first-box position for question {q}')
        bound = len(ids) if marker is None else marker
        nonmarked += marker is None
        candidates.append(list(range(2 if parity == 0 else 1, bound + int(not adjacent_pairs), 2)))
    rngs = [np.random.default_rng(np.random.SeedSequence((seed, q, row['member'])))
            for row in rows]
    first_offsets = stratified_positions(candidates[0], min(total // 2, len(candidates[0])), rngs[0])
    shared_offsets = {p for p in first_offsets if p <= common}
    available_second = [p for p in candidates[1] if p not in shared_offsets]
    second_offsets = stratified_positions(available_second, min(total - len(first_offsets),
                                                                len(available_second)), rngs[1])
    selected = len(first_offsets) + len(second_offsets)
    if selected < total:
        already = set(first_offsets) | {p for p in second_offsets if p <= common}
        available_first = [p for p in candidates[0] if p not in already]
        first_offsets += stratified_positions(available_first, min(total - selected,
                                                                  len(available_first)), rngs[0])
    result = [(q, row['token_ids'], sorted(offsets)) for row, offsets in zip(rows, (first_offsets, second_offsets))
              if offsets]
    if not result:
        raise ValueError(f'No usable frozen prefixes for question {q} at parity {parity}')
    return result, [len(first_offsets), len(second_offsets)], nonmarked


def partition_dense_prefix_banks(shared, *, positions_per_question=DEFAULT_POSITIONS, seed=SEED,
                                 design='interleaved'):
    """Return dense fit/audit banks and the coverage ledger, without reading correctness."""
    if type(positions_per_question) is not int or positions_per_question <= 0 or positions_per_question % 2:
        raise ValueError('Require a positive even number of target positions per question')
    if type(seed) is not int or seed < 0:
        raise ValueError('Expected a nonnegative frozen seed')
    if design not in ('interleaved', 'v4_slots'):
        raise ValueError('Expected interleaved or v4_slots bank design')
    groups = shared['questions']
    if len(groups) != 64:
        raise ValueError('Expected 64 frozen development questions')
    banks = {name: [] for name in BANKS}
    counts = {name: Counter() for name in BANKS}
    slot_counts = {name: Counter() for name in BANKS}
    unmarked = Counter()
    for q, group in enumerate(groups):
        by_slot = {row['member']: row for row in group if row['q'] == q}
        if len(group) != 4 or set(by_slot) != {0, 1, 2, 3}:
            raise ValueError(f'Incomplete frozen slots for question {q}')
        if design == 'interleaved':
            pair_slots = (0, 2)
            even, lengths, missing = allocate_positions([by_slot[slot] for slot in pair_slots], 0,
                    positions_per_question, q, seed, adjacent_pairs=True)
            batches = [('calibration', pair_slots, even, lengths, missing), ('audit', pair_slots,
                [(i, ids, [p + 1 for p in offsets]) for i, ids, offsets in even], lengths, missing)]
        else:
            batches = [(name, slots, *allocate_positions([by_slot[slot] for slot in slots],
                         parity, positions_per_question, q, seed)) for name, (slots, parity) in BANKS.items()]
        for name, slots, picked, lengths, missing in batches:
            banks[name].extend(picked)
            counts[name][q] = sum(lengths)
            slot_counts[name].update(dict(zip(map(str, slots), lengths)))
            unmarked[name] += missing
    fit, audit = (banks[label] for label in ('calibration', 'audit'))
    fit_signatures, audit_signatures = bank_signatures(fit), bank_signatures(audit)
    if fit_signatures & audit_signatures:
        raise ValueError('Dense calibration and audit banks share an exact prefix')
    metadata = {'seed': seed, 'requested_positions_per_question': positions_per_question,
                'design': design,
                'selection': ('Same frozen slots 0/2, adjacent even/odd pairs stratified before first box if observed.'
                              if design == 'interleaved' else
                              'Frozen V4 source slots and parity; stratified offsets before first box if observed.'),
                'scope': 'Same development questions and correlated token positions, not independent validation questions.',
                'short_policy': 'Redistribute within each allowed slot pair, then record unrecoverable shortages.',
                'banks': {}}
    for name, signatures in zip(('calibration', 'audit'), (fit_signatures, audit_signatures)):
        by_question = sorted(counts[name].items())
        n = sum(c for _, c in by_question)
        if len(signatures) != n or {q for q, _ in signatures} != set(range(64)):
            raise ValueError(f'Dense {name} bank has duplicate exact prefixes or missing questions')
        metadata['banks'][name] = {
            'positions': n, 'questions': len(by_question),
            'min_positions_per_question': min(c for _, c in by_question),
            'max_positions_per_question': max(c for _, c in by_question),
            'under_target_questions': sum(c < positions_per_question for _, c in by_question),
            'positions_by_question': [c for _, c in by_question],
            'slot_positions': dict(slot_counts[name]), 'unmarked_eligible_source_traces': unmarked[name],
            'sha256': bank_sha256(banks[name])}
    return fit, audit, metadata
