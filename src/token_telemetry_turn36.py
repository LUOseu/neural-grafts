"""Turn36 full-vocabulary normalized logprobs for the pre-sampler top token IDs."""

from collections import defaultdict
from contextlib import contextmanager

import numpy as np

from token_telemetry_turn35 import NativeTokenTelemetry as CommittedTokenTelemetry


def aligned_top_logprobs(tape, sequence_ids, rows, values):
    """Join projected raw scores to the already-verified committed token order."""
    if (values.ndim != 2 or len(sequence_ids) != len(rows) or not np.isfinite(values).all()
            or (values > .0001).any() or (np.exp(values).sum(axis=1) > 1.0001).any()):
        raise ValueError('Invalid full-vocabulary top-token logprob array')
    offsets, emitted = defaultdict(list), defaultdict(list)
    start = 0
    for ids, tokens, _, _ in tape:
        for offset, (seq, token) in enumerate(zip(ids, tokens), start):
            offsets[seq].append(offset)
            emitted[seq].append(token)
        start += len(ids)
    if start != len(values):
        raise ValueError('Top-token logprobs no longer match the native sampler tape')
    width = values.shape[1]
    outcomes = []
    for seq, row in zip(sequence_ids, rows):
        committed = row['token_ids']
        n = len(committed)
        top_ids = row['raw_top_token_ids']
        if (emitted[seq][:n] != committed or not 0 <= len(emitted[seq]) - n <= 1
                or len(top_ids) != n or any(len(ids) != width for ids in top_ids)):
            raise ValueError('Top-token logprobs cannot be bound to the original token receipts')
        outcomes.append(values[offsets[seq][:n]].tolist())
    return outcomes


class NativeTokenTelemetry(CommittedTokenTelemetry):
    """Preserve the exact Turn35 sampler join and augment it with raw top-token scores."""

    @contextmanager
    def record(self, reference_steps=0):
        project = self.project
        self._top_scores, self._top_reference_errors = [], []

        def project_with_top_scores(raw, top_k):
            projected, ids = project(raw, top_k)
            if top_k:
                positions = ids.to(self.torch.long)
                logprobs = raw.gather(1, positions).float() - projected[:, 2:]
                self._top_scores.append(logprobs)
                if len(self._top_reference_errors) < reference_steps:
                    reference = raw.float().log_softmax(dim=-1).gather(1, positions)
                    self._top_reference_errors.append((logprobs - reference).abs())
            return projected, ids

        self.project = project_with_top_scores
        try:
            with super().record(reference_steps):
                yield
        finally:
            self.project = project

    def reconstruct(self, rows):
        tape = self.tape.copy()
        audit = super().reconstruct(rows)
        if self.top_k:
            values = self.torch.cat(self._top_scores).cpu().numpy()
            ids = [self.requests[output.request_id] for output in self.outputs]
            scores = aligned_top_logprobs(tape, ids, rows, values)
        else:
            scores = [[[] for _ in row['token_ids']] for row in rows]
        for row, logprobs in zip(rows, scores):
            row['raw_top_logprobs_fp32'] = logprobs
        if self._top_reference_errors:
            errors = self.torch.cat(self._top_reference_errors).cpu().numpy()
            max_error = float(errors.max())
            audit['formula_audit']['max_abs_raw_top_logprob'] = max_error
            if not np.isfinite(errors).all() or max_error > .0001:
                raise ValueError(f'Raw top-token logprobs differ from the PyTorch FP32 reference: {max_error}')
        self._top_scores.clear()
        self._top_reference_errors.clear()
        return audit
