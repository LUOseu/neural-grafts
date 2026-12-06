from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from turn38_ln_dpo import choose_checkpoint


def test_select_among_validation_improvements_in_preferred_kl_range_first():
    rows = [{'loss': .41, 'kl': .041, 'lr': .003, 'epochs': 3},
            {'loss': .53, 'kl': .010, 'lr': .0015, 'epochs': 2},
            {'loss': .51, 'kl': .006, 'lr': .0015, 'epochs': 3},
            {'loss': .35, 'kl': .055, 'lr': .003, 'epochs': 2}]
    assert choose_checkpoint(rows, .69)['loss'] == .51
    assert choose_checkpoint([rows[0], rows[-1]], .69)['loss'] == .41
    assert choose_checkpoint(rows, .25) is None


def test_length_normalized_gradient_mean_pair_objective_with_reused_completion():
    torch = pytest.importorskip('torch')
    from turn38_ln_dpo import normalized_preference_coefficients

    ratios = torch.tensor([.13, -.1, .4, -.02, .02, .01, .06], requires_grad=True)
    lengths = [2, 3, 2]
    pairs = [(0, 1), (0, 2)]
    objective, gradient = normalized_preference_coefficients(torch, ratios.detach(), lengths, pairs)
    avgs = [ratios[:2].mean(), ratios[2:5].mean(), ratios[5:].mean()]
    loss = torch.stack([torch.nn.functional.softplus(-10. * (avgs[g] - avgs[b])) for g, b in pairs]).mean()
    loss.backward()
    np.testing.assert_allclose(float(objective), float(loss.detach()), atol=1e-7)
    np.testing.assert_allclose(gradient.numpy(), ratios.grad.numpy(), atol=1e-7)


def test_equal_empirical_means_have_zero_preference_margin_despite_lengths():
    torch = pytest.importorskip('torch')
    from turn38_ln_dpo import normalized_preference_coefficients

    result, _ = normalized_preference_coefficients(torch, torch.tensor([.123]*11), [3, 8], [(0, 1)])
    assert float(result) == pytest.approx(np.log(2), abs=1e-6)
