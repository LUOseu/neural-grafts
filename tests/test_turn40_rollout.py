from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from turn40_rollout import committed, left_pad


def test_left_pad_keeps_independent_groups_and_positions():
    ids, mask = left_pad([[1, 2, 3], [4, 5]], 2, 0)
    assert ids == [[1, 2, 3], [1, 2, 3], [0, 4, 5], [0, 4, 5]]
    assert mask == [[1, 1, 1], [1, 1, 1], [0, 1, 1], [0, 1, 1]]


def test_commit_keeps_the_native_sampled_stop_and_discards_inactive_filler():
    assert committed([1, 8, 3, 4], [-.2, -.35, -.7, -.8], {8}, 4) == ([1, 8], 'stop', [-.2, -.35])
    assert committed([1, 3], [-.2, -.6], {8}, 2) == ([1, 3], 'length', [-.2, -.6])
    with pytest.raises(ValueError):
        committed([1, 3], [-.2, -.6], {8}, 4)
    with pytest.raises(ValueError):
        committed([1, 8], [-.2, float('nan')], {8}, 2)
