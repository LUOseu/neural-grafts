import itertools

import numpy as np
import pytest

from contrastive_spectral import (
    fit_probe, fit_probe_grid, grouped_vote, spectral_weights,
)


def test_probe_recovers_within_question_signal_and_ignores_question_offset():
    rng = np.random.default_rng(4)
    offsets = rng.normal(size=(8, 5))*50
    x = np.repeat(offsets, 4, axis=0)
    correct = np.tile([False, True, True, False], 8)
    x[:, 0] += correct.astype(float) * 6
    x[:, 1:] += rng.normal(size=(32, 4)) * .1
    qids = np.repeat(np.arange(8), 4)
    grid = fit_probe_grid(x, correct, qids, kinds=('fisher', 'ridge'),
                          ridges=(.1, 1.), ranks=(None, 2))
    assert len(grid) == 8
    for probe in grid.values():
        scores = probe.predict(x).reshape(-1, 4)
        assert np.all(scores[:, 1:3].min(axis=1) > scores[:, [0, 3]].max(axis=1))
        assert abs(probe.direction[0]) > .9
    probe = fit_probe(x, correct, qids)
    assert probe.predict(x[0:1]).item() == pytest.approx(probe.predict(x)[0])
    assert np.all(np.isfinite(probe.predict(np.full((2, 5), np.nan))))


def test_integer_weights_depend_on_this_ballot_and_bound_is_preregistered():
    scores = np.array([-100., 0., 1., 100.])
    weights, bound = spectral_weights(scores, beta=.7, cap=2., scale=1000)
    assert weights.dtype.kind == 'i' and np.all(weights >= 1) and weights.max() == bound
    cut, same_bound = spectral_weights(np.array([1.]), beta=.7, cap=2., scale=1000)
    assert same_bound == bound and cut[0] == weights[2]
    uniform, ub = spectral_weights(scores, beta=0.)
    assert np.all(uniform == ub)


def test_dynamic_vote_certification_uses_future_weight_bound_and_fixed_ties():
    answers = np.array([['a', 'a', 'a'], ['a', 'b', 'a'], ['a', 'b', 'a'],
                        ['b', 'a', 'a'], ['b', '', 'b']])
    correct = answers == 'b'
    scores = np.array([[-2, 0, 2], [-2, 0, 2], [-2, 0, 2], [2, 0, -2], [2, 0, -2]])
    result = grouped_vote(answers, correct, scores, beta=.7)
    assert result['winner'].tolist() == ['b', 'a', 'a']
    assert result['calls'].tolist() == [5, 5, 3]
    assert result['flips'] == 0
    assert result['coverage'].tolist() == [True, True, True]
    assert result['wins'].tolist() == [True, False, False]


def test_exact_dynamic_certificate_small_exhaustive():
    answers = np.asarray(list(itertools.product(['a', 'b', ''], repeat=4))).T
    correct = answers == 'b'
    for beta in (0., .3, 1., 2.):
        scores = np.random.default_rng(5).normal(size=answers.shape)
        result = grouped_vote(answers, correct, scores, beta=beta)
        assert result['flips'] == 0
        assert np.all(result['calls'] <= 4)


def test_prefix_only_certifies_strict_positive_integer_hint_and_preserves_ties():
    from contrastive_spectral import PrefixVote

    prefix = PrefixVote(3, 4)
    with pytest.raises(ValueError):
        prefix.add('bad-noninteger', 1.5)
    assert prefix.add('z', 2) is None
    assert prefix.add('a', 4) is None
    assert prefix.add('z', 2) == 'z'


def test_dual_full_ridge_matches_direct_solve():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(8, 15))
    labels = np.tile([False, True, True, False], 2)
    qids = np.repeat(np.arange(2), 4)
    probe = fit_probe(x, labels, qids, kind='ridge', ridge=.2)
    x_q = (x.reshape(2, 4, -1) - x.reshape(2, 4, -1).mean(axis=1, keepdims=True)).reshape(x.shape)
    rhs = x_q.T @ (labels.astype(float) - .5) / len(x)
    covariance = x_q.T @ x_q / len(x)
    expected = np.linalg.solve(covariance + probe.ridge_absolute*np.eye(x.shape[1]), rhs)
    np.testing.assert_allclose(probe.direction, expected / np.linalg.norm(expected), atol=1e-10)
