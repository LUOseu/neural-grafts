from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from token_telemetry_turn36 import aligned_top_logprobs


def test_top_logprob_rows_follow_committed_sequence_and_drop_one_lookahead():
    # A and B share the first two decode steps. The third step is A's
    # speculative async post-stop step and must never reach its receipt.
    tape = [([7, 5], [13, 18], None, None), ([5, 7], [19, 14], None, None), ([7], [15], None, None)]
    sequence_ids = [5, 7]
    tickets = [{'token_ids': [18, 19], 'raw_top_token_ids': [[1, 2], [2, 3]]},
               {'token_ids': [13, 14], 'raw_top_token_ids': [[2, 1], [4, 3]]}]
    lp = np.asarray([[-1., -3.], [-2., -4.], [-1., -5.], [-3., -8.], [-2., -5.]])
    assert aligned_top_logprobs(tape, sequence_ids, tickets, lp) == [
        [[-2., -4.], [-1., -5.]], [[-1., -3.], [-3., -8.]]]


def test_zero_top_width_and_reject_nonfinite_or_non_probability_payload():
    tape = [([5], [4], None, None)]
    tickets = [{'token_ids': [4], 'raw_top_token_ids': [[]]}]
    assert aligned_top_logprobs(tape, [5], tickets, np.empty((1, 0))) == [[[]]]
    tickets[0]['raw_top_token_ids'] = [[2, 3]]
    with pytest.raises(ValueError):
        aligned_top_logprobs(tape, [5], tickets, np.array([[np.nan, -4.]]))
    with pytest.raises(ValueError):
        aligned_top_logprobs(tape, [5], tickets, np.array([[0., -.1]]))
