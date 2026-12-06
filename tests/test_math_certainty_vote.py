import numpy as np

from math_certainty_vote import loo_standardize, replay_weights


def test_normalization_excludes_held_out_question_and_imputes_neutral():
    scores = [[1., 99., None], [3., 101., None]]
    z, calibration = loo_standardize(scores)
    assert calibration[1] == {'center': 2., 'scale': 1., 'other_questions': 1}
    assert calibration[0] == {'center': 100., 'scale': 1., 'other_questions': 1}
    np.testing.assert_equal(z[:, 2], [0, 0])


def test_replay_finds_winner_rescue_and_counts_prefix_tokens():
    labels = np.array([['wrong', 'a'], ['wrong', 'a'], ['right', 'b']])
    correct = np.array([[False, True], [False, True], [True, False]])
    z = np.array([[-2., 2.], [-2., 2.], [2., -2.]])
    lengths = np.full(labels.shape, 10)
    rows = replay_weights([10, 12], labels, correct, z, lengths, (.5,))
    assert rows[0]['winner_correct_qids'] == [12]
    weighted = rows[1]
    assert weighted['rescued_qids'] == [10] and weighted['lost_qids'] == []
    assert weighted['exact_flips'] == 0 and weighted['call_sum'] == 5
    assert weighted['prefix_tokens'] == 50
