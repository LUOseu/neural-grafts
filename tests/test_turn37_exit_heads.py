from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from turn37_exit_heads import positions, support_partition


def test_token_subset_spans_completion_without_duplicates():
    assert positions(5, 7).tolist() == list(range(5))
    assert positions(19, 4).tolist() == [2, 7, 11, 16]
    assert len(np.unique(positions(1007, 32))) == 32


def test_support_split_fixed_and_question_disjoint():
    q = [f'support:{i}' for i in range(120)]
    first, validation = support_partition(q)
    assert len(first) == 96 and len(validation) == 24
    assert set(first).isdisjoint(validation)
    assert set(first + validation) == set(q)
    assert support_partition(list(reversed(q))) == (first, validation)


def test_streamed_fp32_gradient_matches_dense_autograd():
    torch = pytest.importorskip('torch')
    from turn37_exit_heads import initialize
    from turn37_exit_heads_v2 import StreamedLMHead

    torch.manual_seed(72)
    hidden = torch.randn(5, 7)
    old = torch.randn(11, 7)
    target = torch.tensor([0, 2, 8, 3, 10])
    coeff = torch.tensor([1., .5, -1., -.5, .1]) * .2
    for mode in ('bias', 'rank'):
        head = StreamedLMHead(old, 4)
        learn = initialize(torch, mode, 7, 11, hidden.device, rank=3)
        change = learn.get('B', learn.get('bias'))
        change.copy_(torch.randn_like(change) * .07)
        original = hidden @ old.T
        logz = original.logsumexp(dim=1)
        streamed_delta, streamed_kl = head.streamed_gradient(hidden, target, logz + .012, learn, coeff, .23)
        trained = {k: v.detach().clone().requires_grad_(True) for k, v in learn.items()}
        shift = (hidden @ trained['A']) @ trained['B'] if mode == 'rank' else trained['bias']
        policy = original + shift
        new_lp, lp = policy.log_softmax(dim=1), original.log_softmax(dim=1)
        kl = (new_lp.exp() * (new_lp - lp)).sum(1)
        selected = (new_lp - lp)[torch.arange(len(target)), target]
        loss = (coeff * selected).sum() + .23 * kl.mean()
        loss.backward()
        np.testing.assert_allclose(streamed_delta.detach().numpy(), selected.detach().numpy(), rtol=1e-5, atol=2e-6)
        np.testing.assert_allclose(streamed_kl.detach().numpy(), kl.detach().numpy(), rtol=1e-5, atol=2e-6)
        for key in learn:
            np.testing.assert_allclose(learn[key].grad.detach().numpy(), trained[key].grad.detach().numpy(),
                                       rtol=1e-5, atol=2e-6)
