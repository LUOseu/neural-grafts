import numpy as np
import pytest

from contrastive_steering import fit_basis, payload, steering_candidates


def synthetic_pairs(shift=True):
    rng = np.random.default_rng(17)
    contrasts = .1 * rng.normal(size=(12, 16))
    contrasts[:, 0] += .75
    offsets = rng.normal(size=(12, 16)) * 5 if shift else np.zeros((12, 16))
    hidden = np.stack((offsets + contrasts / 2, offsets - contrasts / 2), axis=1).reshape(-1, 16)
    labels = np.tile([True, False], 12)
    questions = np.repeat(np.arange(12), 2)
    return hidden, labels, questions


def test_shared_question_offsets_and_uniform_outcome_groups_do_not_rotate_basis():
    shifted, labels, questions = synthetic_pairs()
    unshifted, _, _ = synthetic_pairs(False)
    gapped = np.vstack((shifted, [[1000.] * shifted.shape[1]]))
    shifted_fit = fit_basis({20: gapped}, np.r_[labels, True], np.r_[questions, 999])
    unshifted_fit = fit_basis({20: unshifted}, labels, questions)
    layer = shifted_fit[20]
    assert layer.mixed_questions == 12
    assert layer.vectors.shape == (8, 16)
    assert layer.vectors[0, 0] > .98
    np.testing.assert_allclose(layer.vectors, unshifted_fit[20].vectors, atol=1e-10)
    np.testing.assert_allclose(layer.vectors @ layer.vectors.T, np.eye(8), atol=1e-10)


def test_steering_budget_balanced_sign_and_relative_residual_norm():
    x, y, q = synthetic_pairs()
    bases = fit_basis(dict.fromkeys((14, 20, 24, 27), x), y, q)
    arms = steering_candidates(bases, seed=5, budget=12)
    assert len(arms) == 13
    assert arms[0].id == 'zero' and payload(arms[0], bases) == {}
    assert {arm.rank for arm in arms[1:]} == {1, 4, 8}
    assert len({arm.id for arm in arms}) == len(arms)
    assert {arm.layer for arm in arms[1:]} == set(bases)
    for a, b in zip(arms[1::2], arms[2::2]):
        assert a.layer == b.layer
        a_hook, b_hook = payload(a, bases)[a.layer], payload(b, bases)[b.layer]
        np.testing.assert_allclose(a_hook, -b_hook, rtol=0, atol=0)
        np.testing.assert_allclose(np.linalg.norm(a_hook), a.scale * bases[a.layer].hidden_norm, rtol=1e-6)
    assert [arm.to_json() for arm in arms] == [arm.to_json() for arm in steering_candidates(bases, seed=5, budget=12)]


def test_degenerate_panel_is_reported_instead_of_using_unpaired_questions():
    with pytest.raises(ValueError, match='mixed'):
        fit_basis({20: np.ones((6, 4))}, np.ones(6, dtype=bool), np.arange(6))
