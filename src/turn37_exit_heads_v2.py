"""Use one BF16 projection for both policy and reference in the forward KL."""

from turn37_exit_heads import StreamedLMHead as CachedLMHead


class StreamedLMHead(CachedLMHead):
    def transformed_statistics(self, hidden, target, reference_template, params, latent):
        torch = self.torch
        base_logz = torch.full_like(reference_template, -float('inf'))
        logz = torch.full_like(base_logz, -float('inf'))
        expected_shift = torch.zeros_like(logz)
        for lo, hi in self.windows():
            delta = self.shift(latent, params, lo, hi)
            base_logits = self.base(hidden, lo, hi)
            # BF16 GEMM can round differently when hidden batch shapes change.
            # Compute both distributions from the identical raw projection here.
            base_logz = torch.logaddexp(base_logz, base_logits.logsumexp(dim=1))
            z = base_logits + delta
            local_logz = z.logsumexp(dim=1)
            local_shift = ((z - local_logz[:, None]).exp() * delta).sum(dim=1)
            next_logz = torch.logaddexp(logz, local_logz)
            expected_shift = (logz - next_logz).exp() * expected_shift + (local_logz - next_logz).exp() * local_shift
            logz = next_logz
        selected_shift = (params['bias'][target] if latent is None else
                          (latent * params['B'][:, target].T).sum(dim=1))
        normalization_shift = logz - base_logz
        return selected_shift - normalization_shift, expected_shift - normalization_shift, logz, expected_shift
