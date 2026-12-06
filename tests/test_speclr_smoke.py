import numpy as np

from speclr_smoke import LoRASpec, draw_spec, perturbations


def test_rms_and_fixed_projection():
    shape = (20, 13)
    for rank in (4, 8):
        for family in ('gaussian', 'speclr'):
            spec = draw_spec('layer', shape, rank, family, 27, 0.002)
            same = draw_spec('layer', shape, rank, family, 27, 0.002)
            other = draw_spec('second_layer', shape, rank, family, 27, 0.002)
            assert np.array_equal(spec.left, same.left)
            assert np.array_equal(spec.right, same.right)
            assert not np.array_equal(spec.left, other.left)
            delta = (spec.left @ spec.right.T) * spec.scale
            np.testing.assert_allclose(np.sqrt(np.mean(delta**2)), .002, rtol=8e-7)
            if family == 'speclr':
                sv = np.linalg.svd(delta, compute_uv=False)
                np.testing.assert_allclose(sv[:rank], np.repeat(sv[0], rank), rtol=8e-7)


def test_antithetic_flip_and_peft_scale():
    spec = draw_spec('layer', (20, 13), 4, 'speclr', 27, .002)
    a, b = spec.peft_tensors(sign=1)
    aa, bb = spec.peft_tensors(sign=-1)
    assert np.array_equal(a, aa)
    assert np.array_equal(b, -bb)
    np.testing.assert_allclose(b @ a, (spec.left @ spec.right.T) * spec.scale, atol=1e-9)
    assert isinstance(spec, LoRASpec)


def test_equal_budget_sign_policy():
    root = 2861
    seeds = perturbations(root)
    assert set(seeds) == {'first', 'flip', 'independent'}
    assert seeds['first'] == (root, 1)
    assert seeds['flip'] == (root, -1)
    assert seeds['independent'][0] != root and seeds['independent'][1] == 1
