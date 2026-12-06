from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from native_online_certainty import capture_scores, pair_receipts


def test_first_marker_zero_and_missing_are_not_a_zero_score():
    assert capture_scores([2., 4., 8., 10.], 2)['pre_boxed_self_certainty'] == 3.
    assert capture_scores([2., 4.], None)['pre_boxed_self_certainty'] is None
    assert capture_scores([2., 4.], 0)['pre_boxed_self_certainty'] is None


def test_seed_and_token_changes_are_counted_separately():
    native = [{'q': 0, 'slot': 0, 'seed': 42, 'answer': '2', 'correct': True, 'token_ids': [1, 2]}]
    observed = [native[0] | {'token_ids': [1, 3]}]
    assert pair_receipts(native, observed)['token_mismatch_tickets'] == 1
    assert pair_receipts(native, observed)['normalized_answer_mismatch_tickets'] == 0
    with pytest.raises(ValueError, match='coordinate'):
        pair_receipts(native, [observed[0] | {'slot': 1}])


def test_async_commit_accepts_only_one_trailing_lookahead_and_same_prefix():
    from native_online_certainty import trim_uncommitted

    assert trim_uncommitted([31, 19, 11], [31, 19], [1.0, 2.0, 99.0], 'stop') == ([1.0, 2.0], 1)
    with pytest.raises(ValueError, match='shared prefix'):
        trim_uncommitted([31, 17, 11], [31, 19], [1.0, 2.0, 99.0], 'stop')
    with pytest.raises(ValueError):
        trim_uncommitted([31, 19, 11, 10], [31, 19], [1.0, 2.0, 99.0, 99.0], 'stop')
