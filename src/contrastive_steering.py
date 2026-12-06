#!/usr/bin/env python3
"""Support-only contrastive residual bases and deterministic signed steering proposals."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class LayerBasis:
    layer: int
    vectors: np.ndarray
    hidden_norm: float
    mixed_questions: int
    spectrum: tuple[float, ...]
    mean_contrast_norm: float

    def to_json(self, *, include_vectors=False):
        data = {
            'layer': self.layer,
            'rank': len(self.vectors),
            'hidden_size': self.vectors.shape[1],
            'hidden_norm': self.hidden_norm,
            'mixed_questions': self.mixed_questions,
            'spectrum': list(self.spectrum),
            'mean_contrast_norm': self.mean_contrast_norm,
        }
        if include_vectors:
            data['vectors'] = self.vectors.tolist()
        return data


@dataclass(frozen=True)
class SteeringCandidate:
    id: str
    layer: int | None
    rank: int
    scale: float
    coefficients: tuple[float, ...]

    def to_json(self):
        return asdict(self) | {'coefficients': list(self.coefficients)}


def _oriented_basis(contrasts, max_rank):
    """Keep the positive mean contrast, then SVD its orthogonal residual."""
    signed_mean = contrasts.mean(axis=0)
    mean_norm = float(np.linalg.norm(signed_mean))
    scale = float(np.linalg.norm(contrasts))
    epsilon = np.finfo(np.float64).eps * max(contrasts.shape) * scale
    if not scale:
        raise ValueError('Mixed support questions yielded no hidden-state contrast')

    rows, spectrum = [], []
    residual = contrasts
    if mean_norm > epsilon:
        direction = signed_mean / mean_norm
        rows.append(direction)
        spectrum.append(float(np.linalg.norm(contrasts @ direction)))
        residual = contrasts - np.outer(contrasts @ direction, direction)

    # The number of questions is much smaller than the residual dimension.
    eig, left = np.linalg.eigh(residual @ residual.T)
    for j in np.argsort(eig)[::-1]:
        if len(rows) >= max_rank or eig[j] <= 0:
            break
        component = left[:, j] @ residual
        for previous in rows:
            component -= float(component @ previous) * previous
        strength = float(np.linalg.norm(component))
        if strength <= epsilon:
            break
        direction = component / strength
        pivot = int(np.argmax(np.abs(direction)))
        rows.append(direction if direction[pivot] >= 0 else -direction)
        spectrum.append(strength)
    return np.stack(rows), tuple(spectrum), mean_norm


def fit_basis(hidden_sites, labels, questions, *, max_rank=8):
    """Fit only on support. Each mixed-outcome question gets one matched contrast."""
    labels = np.asarray(labels)
    questions = np.asarray(questions)
    if (labels.ndim != 1 or questions.shape != labels.shape or not len(labels)
            or not np.isin(labels, [0, 1]).all() or max_rank < 1 or not hidden_sites):
        raise ValueError('Expected aligned support labels, question IDs and hidden sites.')
    correct = labels.astype(bool)
    question_groups = [np.flatnonzero(questions == q) for q in np.unique(questions)]
    mixed = [(indices[correct[indices]], indices[~correct[indices]]) for indices in question_groups
             if np.any(correct[indices]) and not np.all(correct[indices])]
    if not mixed:
        raise ValueError('No mixed-outcome support questions for within-question contrasts')

    bases = {}
    for layer, raw in sorted(hidden_sites.items()):
        x = np.asarray(raw, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] != len(labels) or not x.shape[1] or not np.isfinite(x).all():
            raise ValueError(f'Layer {layer} has missing or invalid support embeddings')
        hidden_norm = float(np.median(np.linalg.norm(x, axis=1)))
        if hidden_norm == 0:
            raise ValueError(f'Layer {layer} has zero median residual norm')
        contrasts = np.stack([x[success].mean(axis=0) - x[failure].mean(axis=0) for success, failure in mixed])
        vectors, spectrum, mean_norm = _oriented_basis(contrasts, max_rank)
        bases[int(layer)] = LayerBasis(int(layer), vectors, hidden_norm, len(mixed), spectrum, mean_norm)
    return bases


def steering_candidates(bases, *, seed=75113, budget=12, scales=(.01, .03, .06), ranks=(1, 4, 8)):
    """Prepare a capped sign-paired search. The first nominal amplitude covers all layers."""
    if budget < 0 or budget % 2 or not bases or not scales or not ranks:
        raise ValueError('Require an even nonnegative budget and nonempty search grid')
    if (min(ranks) < 1 or len(set(ranks)) != len(ranks)
            or not np.isfinite(scales).all() or min(scales) <= 0 or len(set(scales)) != len(scales)):
        raise ValueError('Ranks and scales must be distinct and positive')
    rng = np.random.default_rng(seed)
    ordered_layers = sorted(bases)
    ordered_scales = sorted(scales, key=lambda scale: (abs(scale - .03), scale))
    candidates = [SteeringCandidate('zero', None, 0, 0., ())]
    schedules = []
    for rank_index, rank in enumerate(ranks):
        offset = rank_index % len(ordered_layers)
        shifted = ordered_layers[offset:] + ordered_layers[:offset]
        schedules.append([(layer, rank) for layer in shifted if len(bases[layer].vectors) >= rank])
    order = [*schedules[0], *(arm for group in schedules[1:] for arm in group[:1]),
             *(arm for group in schedules[1:] for arm in group[1:])]
    for scale in ordered_scales:
        for layer, rank in order:
            if len(candidates) - 1 >= budget:
                return candidates
            coefficients = np.ones(1) if rank == 1 else rng.normal(size=rank)
            coefficients /= np.linalg.norm(coefficients)
            for sign, sign_tag in ((1, 'pos'), (-1, 'neg')):
                name = f'l{layer}_r{rank}_s{scale:g}_{sign_tag}'
                candidates.append(SteeringCandidate(name, layer, rank, float(scale),
                                                    tuple((sign * coefficients).tolist())))
    return candidates


def payload(candidate, bases):
    """Map a proposal to a layer delta with a specified fraction of typical residual L2."""
    if candidate.layer is None:
        return {}
    basis = bases[candidate.layer]
    coeff = np.asarray(candidate.coefficients)
    if (coeff.shape != (candidate.rank,) or candidate.rank > len(basis.vectors)
            or not np.isclose(np.linalg.norm(coeff), 1.)):
        raise ValueError('Expected a unit-length coefficient vector on a fitted basis')
    return {candidate.layer: np.asarray(candidate.scale * basis.hidden_norm *
                                         (coeff @ basis.vectors[:candidate.rank]), dtype=np.float32)}
