import math
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from token_telemetry_turn35 import summarize_trace


def test_summary_preserves_aligned_raw_values_and_first_box_boundary():
    result = summarize_trace(np.array([[.1, 2., -.9], [.2, 3., -.5], [.3, 4., -.6]]),
                             np.array([[7, 6], [4, 7], [6, 4]]), 2)
    assert result['entropy_trace_fp32'] == [.1, .2, .3]
    assert result['raw_top_token_ids'] == [[7, 6], [4, 7], [6, 4]]
    assert result['chosen_raw_logprob_trace_fp32'] == [-.9, -.5, -.6]
    assert result['pre_boxed_self_certainty'] == 2.5
    assert summarize_trace(np.array([[.1, .2, -.3]]), np.empty((1, 0)), None)['pre_boxed_self_certainty'] is None


def test_summary_rejects_shape_and_nonfinite_values():
    with pytest.raises(ValueError):
        summarize_trace(np.array([[.3, .2, -math.inf]]), np.array([[3, 1]]), None)
    with pytest.raises(ValueError):
        summarize_trace(np.array([[.3, .2, -.4]]), np.array([[3, 1], [1, 2]]), None)
