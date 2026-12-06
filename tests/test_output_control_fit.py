import numpy as np
import pytest

from output_control_fit import OutputController, fit_output_control, matched_scale, prefix_metrics, random_bias


def direct_rrr(hidden, shift, qids, ridge, rank):
    """Dense weighted reference SVD in the whitened ridge geometry."""
    _, ids, counts = np.unique(qids, return_inverse=True, return_counts=True)
    weight = 1. / (len(counts) * counts[ids])
    gauge = shift - shift.mean(axis=1, keepdims=True)
    hx = np.sum(hidden * weight[:, None], axis=0)
    gy = np.sum(gauge * weight[:, None], axis=0)
    x, y = (hidden-hx)*np.sqrt(weight[:, None]), (gauge-gy)*np.sqrt(weight[:, None])
    lower = np.linalg.cholesky(np.einsum('ni,nj->ij', x, x)+ridge*np.eye(x.shape[1]))
    s = np.linalg.solve(lower, np.einsum('ni,nj->ij', x, y))
    u, d, vh = np.linalg.svd(s, full_matrices=False)
    rank_s = (u[:, :rank]*d[:rank])@vh[:rank]
    return hx, gy, np.linalg.solve(lower.T, rank_s)


def test_streaming_rrr_matches_direct_whitened_svd_unequal_question_weights():
    rng = np.random.default_rng(20)
    h, shift = rng.normal(size=(13, 6)), rng.normal(size=(13, 25))
    questions = [1] * 6 + [2] * 4 + [3] * 3
    hx, gy, w = direct_rrr(h, shift, questions, ridge=.17, rank=3)
    fitted = fit_output_control(h, shift, questions, ridge=.17, rank=3, vocab_block=7)
    np.testing.assert_allclose(fitted.mean_hidden, hx, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(fitted.mean_shift, gy, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(fitted.left@fitted.right, w, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(fitted.predict(h).mean(axis=-1), 0, atol=1e-10)
    assert fitted.rank == 3


def test_memmap_and_affine_gauge_with_roundtrip(tmp_path):
    rng = np.random.default_rng(21)
    hidden = rng.normal(size=(10, 4))
    d = rng.normal(size=(10, 7))
    common = np.broadcast_to(rng.normal(size=(10, 1)), d.shape) * 2e4
    path = tmp_path / 'deltas.npy'
    delta = np.lib.format.open_memmap(path, mode='w+', dtype=np.float64, shape=d.shape)
    delta[:] = d + common
    qids = list(range(len(hidden)))
    original = fit_output_control(hidden, d, qids, ridge=.1, rank=2, vocab_block=2)
    centered = fit_output_control(hidden, delta, qids, ridge=.1, rank=2, vocab_block=3)
    np.testing.assert_allclose(centered.predict(hidden), original.predict(hidden), atol=3e-11)
    archive = tmp_path / 'conditional.npz'
    centered.save(archive, provenance={'support_sha256': 'frozen'})
    loaded = OutputController.load(archive)
    assert loaded.provenance['support_sha256'] == 'frozen'
    np.testing.assert_allclose(loaded.predict(hidden, 2.0), 2*centered.predict(hidden))
    zero = loaded.rank_zero()
    assert zero.rank == 0
    np.testing.assert_allclose(zero.predict(hidden), np.broadcast_to(centered.mean_shift, d.shape))


def test_degenerate_and_invalid_fits():
    h, d = np.ones((5, 3)), np.ones((5, 9))
    flat = fit_output_control(h, d, list(range(5)), rank=3, vocab_block=2)
    np.testing.assert_array_equal(flat.predict(h), np.zeros_like(d))
    assert fit_output_control(h, d, list(range(5)), rank=0).rank == 0
    with pytest.raises(ValueError):
        fit_output_control(h, d, list(range(5)), ridge=0, rank=3)
    with pytest.raises(ValueError):
        fit_output_control(h, d, [1], rank=2)
    with pytest.raises(ValueError):
        fit_output_control(h, d, list(range(5)), rank=10)
    d[1, 4] = np.nan
    with pytest.raises(ValueError):
        fit_output_control(h, d, list(range(5)), vocab_block=2)


def test_full_vocab_kl_calibration_and_flip_concordance():
    base = np.array([[0., 2., -1.], [4., -3., 2.], [3., 3.1, -2.]])
    shift = np.array([[2., -3., 0.], [-2., 0., 2.], [1., -2., 0.]])
    qids = ['x', 'x', 'y']
    predicted = shift/3.
    cal = matched_scale(base, shift, predicted, qids, max_scale=4., temperature=.6, batch=1)
    assert cal['matched']
    assert cal['scale'] == pytest.approx(3., abs=3e-5)
    assert cal['target_kl'] == pytest.approx(cal['controller_kl'], abs=1e-6)
    comparison = prefix_metrics(base, shift, predicted, qids, scale=cal['scale'], temperature=.6, batch=2)
    assert comparison['deep_to_controller_kl'] < 1e-10
    assert comparison['deep_argmax_flips'] == 3
    assert comparison['deep_flips_recovered'] == 3
    assert comparison['relative_shift_rmse'] < 1e-5
    rejected = matched_scale(base, shift, predicted, qids, max_scale=.5)
    assert rejected['scale'] == .5
    assert rejected['matched'] is False


def test_random_bias_reproducible_and_centers_vocabulary():
    chosen = random_bias(102, 2861)
    np.testing.assert_array_equal(chosen, random_bias(102, 2861))
    assert chosen.mean() == pytest.approx(0, abs=1e-12)
    assert chosen.std() > .5


def test_lazy_teacher_and_prediction_sources_support_column_and_row_passes():
    from output_control_fit import PairedLogitShift, PredictedLogitShift

    rng = np.random.default_rng(22)
    h, base, delta = rng.normal(size=(7, 4)), rng.normal(size=(7, 13)), rng.normal(size=(7, 13))
    target = PairedLogitShift(base, base + delta)
    fit = fit_output_control(h, target, [0, 0, 1, 2, 2, 2, 3], rank=2, vocab_block=3)
    predicted = PredictedLogitShift(fit, h)
    np.testing.assert_allclose(predicted[:, 1:3], fit.predict(h)[:, 1:3])
    np.testing.assert_allclose(predicted[1:3], fit.predict(h[1:3]))
    streamed = prefix_metrics(base, target, predicted, batch=2)
    dense = prefix_metrics(base, delta, fit.predict(h), batch=2)
    assert streamed['relative_shift_rmse'] == pytest.approx(dense['relative_shift_rmse'])
    assert streamed['deep_to_controller_kl'] == pytest.approx(dense['deep_to_controller_kl'])


def test_weighted_fit_uses_relative_position_mass_with_equal_question_mass():
    h=np.array([[1.,0.],[3.,0.],[20.,0.],[28.,0.]])
    y=np.array([[3.,-3.],[9.,-9.],[20.,-20.],[40.,-40.]])
    q=[0,0,1,1]
    relative=np.array([1.,3.,5.,5.])
    fitted=fit_output_control(h,y,q,rank=1,position_weights=relative)
    # Equivalent dense problem with integer replication within each question.
    repeated=np.repeat(np.arange(4),relative.astype(int))
    direct=fit_output_control(h[repeated],y[repeated],np.asarray(q)[repeated],rank=1)
    np.testing.assert_allclose(fitted.mean_hidden,direct.mean_hidden)
    np.testing.assert_allclose(fitted.predict(h),direct.predict(h),atol=1e-9)
    with pytest.raises(ValueError,match='positive'):
        fit_output_control(h,y,q,rank=1,position_weights=[1,0,1,1])


def test_entropy_weights_handle_ties_and_rank_only_within_question():
    from output_control_fit import entropy_position_weights

    logits=np.array([[0.,0.,0.],[50.,0.,0.],[0.,0.,0.],[0.,0.,0.]])
    weights=entropy_position_weights(logits,[0,0,1,1],temperature=.6)
    np.testing.assert_allclose(weights,[4.,1.,2.5,2.5])
