"""Frozen exit transforms and exact vocabulary-chunked optimization."""

import hashlib
import math

import numpy as np


def positions(tokens, cap):
    if tokens < 1 or cap < 1:
        raise ValueError('Expected a nonempty completion and token budget')
    count = min(tokens, cap)
    return ((2 * np.arange(count, dtype=np.int64) + 1) * tokens) // (2 * count)


def support_partition(question_ids):
    if len(question_ids) != 120 or len(set(question_ids)) != 120:
        raise ValueError('Expected 120 unique support question IDs')
    ranked = sorted(question_ids, key=lambda q: hashlib.sha256(f'turn37:{q}'.encode()).digest())
    return ranked[:96], ranked[96:]


def initialize(torch, kind, hidden, vocab, device, rank=32):
    if kind == 'bias':
        return {'bias': torch.zeros(vocab, dtype=torch.float32, device=device)}
    if kind != 'rank':
        raise ValueError('Only bias and factored exit transforms are supported')
    rng = torch.Generator(device=device).manual_seed(370036)
    return {'A': torch.randn((hidden, rank), generator=rng, device=device).float() / math.sqrt(hidden),
            'B': torch.zeros((rank, vocab), dtype=torch.float32, device=device)}


def checkpoint(parameters):
    def saved(key):
        value = parameters.get(key)
        return None if value is None else value.detach().cpu()

    return {'kind': 'bias' if 'bias' in parameters else 'rank', 'bias': saved('bias'), 'A': saved('A'), 'B': saved('B')}


class StreamedLMHead:
    """Recompute each frozen vocabulary projection so no complete logits bank survives."""

    def __init__(self, weight, chunk_vocab=8192):
        if weight.ndim != 2 or weight.requires_grad or chunk_vocab < 1:
            raise ValueError('Expected immutable vocab-by-hidden weights and a positive chunk size')
        import torch

        self.torch, self.weight, self.chunk_vocab = torch, weight, chunk_vocab
        self.vocab, self.hidden = weight.shape

    def windows(self):
        for start in range(0, self.vocab, self.chunk_vocab):
            yield start, min(self.vocab, start + self.chunk_vocab)

    def base(self, hidden, lo, hi):
        return (hidden @ self.weight[lo:hi].T).float()

    def latent(self, hidden, params):
        return hidden.float() @ params['A'] if 'A' in params else None

    def shift(self, latent, params, lo, hi):
        if latent is None:
            return params['bias'][None, lo:hi]
        return latent @ params['B'][:, lo:hi]

    def base_statistics(self, hidden, target):
        """True full-vocab log-normalizer, sampled logprob and raw entropy."""
        torch = self.torch
        lz = torch.full((len(hidden),), -float('inf'), dtype=torch.float32, device=hidden.device)
        ex = torch.zeros_like(lz)
        sampled = torch.zeros_like(lz)
        for lo, hi in self.windows():
            z = self.base(hidden, lo, hi)
            chunk_lz = z.logsumexp(dim=1)
            chunk_exp = ((z - chunk_lz[:, None]).exp() * z).sum(dim=1)
            next_lz = torch.logaddexp(lz, chunk_lz)
            ex = (lz - next_lz).exp() * ex + (chunk_lz - next_lz).exp() * chunk_exp
            lz = next_lz
            local_target = target - lo
            pick = z.gather(1, local_target.clamp(0, hi - lo - 1)[:, None])[:, 0]
            sampled += torch.where((local_target >= 0) & (local_target < hi - lo), pick, 0.)
        return lz, sampled - lz, (lz - ex).clamp_min(0.)

    def transformed_statistics(self, hidden, target, base_logz, params, latent):
        torch = self.torch
        lz = torch.full_like(base_logz, -float('inf'))
        expected_shift = torch.zeros_like(lz)
        for lo, hi in self.windows():
            delta = self.shift(latent, params, lo, hi)
            z = self.base(hidden, lo, hi) + delta
            chunk_lz = z.logsumexp(dim=1)
            chunk_delta = ((z - chunk_lz[:, None]).exp() * delta).sum(dim=1)
            next_lz = torch.logaddexp(lz, chunk_lz)
            expected_shift = (lz - next_lz).exp() * expected_shift + (chunk_lz - next_lz).exp() * chunk_delta
            lz = next_lz
        sampled_delta = (params['bias'][target] if latent is None else
                         (latent * params['B'][:, target].T).sum(dim=1))
        diff_lz = lz - base_logz
        return sampled_delta - diff_lz, expected_shift - diff_lz, lz, expected_shift

    def streamed_gradient(self, hidden, target, base_logz, params, coefficients, kl_coef):
        """Differentiate sum(coeff*logratio) + kl_coef*mean(KL(policy||base))."""
        torch = self.torch
        latent = self.latent(hidden, params)
        ratio, kl, logz, avg_shift = self.transformed_statistics(hidden, target, base_logz, params, latent)
        coeff = coefficients(ratio) if callable(coefficients) else coefficients
        latent_grad = torch.zeros_like(latent) if latent is not None else None
        vocab_grad = torch.empty_like(params['B'] if latent is not None else params['bias'])
        for lo, hi in self.windows():
            delta = self.shift(latent, params, lo, hi)
            policy = (self.base(hidden, lo, hi) + delta - logz[:, None]).exp()
            logits_grad = policy * (-coeff[:, None] + kl_coef * (delta - avg_shift[:, None]) / len(hidden))
            local_target = target - lo
            coeff_local = torch.where((local_target >= 0) & (local_target < hi - lo), coeff, 0.)
            logits_grad.scatter_add_(1, local_target.clamp(0, hi - lo - 1)[:, None], coeff_local[:, None])
            if latent is None:
                vocab_grad[lo:hi] = logits_grad.sum(dim=0)
            else:
                vocab_grad[:, lo:hi] = latent.T @ logits_grad
                latent_grad += logits_grad @ params['B'][:, lo:hi].T
        if latent is None:
            params['bias'].grad = vocab_grad
        else:
            params['B'].grad = vocab_grad
            params['A'].grad = hidden.float().T @ latent_grad
        return ratio, kl
