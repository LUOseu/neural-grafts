#!/usr/bin/env python3
"""CPU-only grouped closed-form probes and bounded exact trajectory voting."""

from collections import Counter
from dataclasses import dataclass
from numbers import Integral

import numpy as np


@dataclass(frozen=True)
class Probe:
    kind: str
    ridge: float
    rank: object
    direction: np.ndarray
    feature_center: np.ndarray
    location: float
    scale: float
    n_mixed_questions: int
    valid_features: int
    ridge_absolute: float

    def predict(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != len(self.direction):
            raise ValueError('Expected the frozen probe feature width')
        filled = np.where(np.isfinite(x), x, self.feature_center)
        raw = np.einsum('ij,j->i', filled - self.feature_center, self.direction)
        return (raw - self.location) / self.scale

    def metadata(self):
        return {'kind': self.kind, 'ridge': self.ridge, 'rank': self.rank,
                'ridge_absolute': self.ridge_absolute, 'n_mixed_questions': self.n_mixed_questions,
                'valid_features': self.valid_features, 'feature_width': len(self.direction),
                'score_location': self.location, 'score_scale': self.scale}


def _support_data(x, correct, qids):
    x = np.asarray(x, dtype=float)
    flags, qids = np.asarray(correct), np.asarray(qids)
    if (x.ndim != 2 or min(x.shape) < 1 or flags.shape != (len(x),)
            or qids.shape != (len(x),) or not np.isin(flags, (False, True)).all()):
        raise ValueError('Expected nonempty features [ballot, feature] and aligned question IDs and labels')
    flags = flags.astype(bool)
    _, groups, counts = np.unique(qids, return_inverse=True, return_counts=True)
    weights = 1. / (len(counts) * counts[groups])
    finite = np.isfinite(x)
    observed_weight = weights @ finite
    center = np.divide(weights @ np.where(finite, x, 0.), observed_weight,
                       out=np.zeros(x.shape[1]), where=observed_weight > 0.)
    valid = observed_weight > 0.
    x = np.where(finite, x, center) - center
    question_x = np.zeros((len(counts), x.shape[1]))
    np.add.at(question_x, groups, x)
    question_y = np.bincount(groups, weights=flags, minlength=len(counts)) / counts
    residuals = x - question_x[groups] / counts[groups, None]
    mixed = int(np.sum((question_y > 0.) & (question_y < 1.)))
    return x, flags, groups, question_y[groups], residuals, weights, center, int(valid.sum()), mixed


def _ridge_directions(data, rhs, ridges, ranks):
    """Use a primal or dual Gram eigensolve according to the smaller dimension."""
    n, d = data.shape
    generator = data.T if n < d else None
    covariance = data @ data.T if generator is not None else data.T @ data
    eigenvalue, eigenvector = np.linalg.eigh(covariance)
    eigenvalue = np.maximum(eigenvalue, 0.)
    epsilon = np.finfo(float).eps * max(n, d) * max(1., float(eigenvalue[-1]))
    active = eigenvalue > epsilon
    ridge_scale = max(float(eigenvalue.sum()) / min(n, d), 1e-12)
    if generator is None:
        projected = eigenvector.T @ rhs
    else:
        projected = eigenvector.T @ (data @ rhs)
    guide_length = float(np.linalg.norm(rhs))
    if guide_length <= 1e-14:
        for ridge in ridges:
            for rank in ranks:
                yield ridge, rank, ridge * ridge_scale, np.zeros(d)
        return
    # Retain the supervised contrast even when it lies in the null space of
    # within-class covariance. Add leading covariance directions for denoising.
    ceiling = max((rank for rank in ranks if rank is not None), default=0)
    basis = [rhs / guide_length]
    if ceiling > 1:
        for index in np.flatnonzero(active)[::-1]:
            vector = (eigenvector[:, index].copy() if generator is None else
                      generator @ eigenvector[:, index] / np.sqrt(eigenvalue[index]))
            stacked = np.asarray(basis)
            vector -= stacked.T @ (stacked @ vector)
            norm = float(np.linalg.norm(vector))
            if norm > 1e-10:
                basis.append(vector / norm)
            if len(basis) == ceiling:
                break
    basis = np.asarray(basis).T
    small = data @ basis
    low_rank_covariance = small.T @ small
    low_rank_rhs = basis.T @ rhs
    for ridge in ridges:
        penalty = ridge * ridge_scale
        for rank in ranks:
            if rank is not None:
                keep = min(rank, len(low_rank_rhs))
                regularized = low_rank_covariance[:keep, :keep] + penalty * np.eye(keep)
                direction = basis[:, :keep] @ np.linalg.solve(regularized, low_rank_rhs[:keep])
            elif generator is None:
                direction = eigenvector @ (projected / (eigenvalue + penalty))
            else:
                direction = (rhs - generator @ (eigenvector @ (projected / (eigenvalue + penalty)))) / penalty
            yield ridge, rank, penalty, direction


def fit_probe_grid(x, correct, qids, *, kinds=('fisher', 'ridge'), ridges=(.1,), ranks=(None,)):
    """Fit closed-form scores using support questions weighted equally.

    Residualize both features and ridge targets within each support question to
    suppress prompt-level effects. Prediction uses fixed support-derived feature
    imputation and marginal score calibration so each ballot scores independently.
    """
    kinds, ridges, ranks = tuple(kinds), tuple(map(float, ridges)), tuple(ranks)
    if (not kinds or not ridges or not ranks or set(kinds) - {'fisher', 'ridge'}
            or any(not np.isfinite(value) or value <= 0 for value in ridges)
            or any(rank is not None and (not isinstance(rank, (int, np.integer)) or rank < 1) for rank in ranks)):
        raise ValueError('Expected Fisher/ridge, finite positive ridge values, and positive optional ranks')
    centered, flags, _, question_y, x_q, weights, center, valid, mixed = _support_data(x, correct, qids)
    probes = {}
    for kind in kinds:
        # Both directions are zero if no question contains within-question signal.
        rhs = (weights * (flags - question_y)) @ x_q
        fit_x = x_q
        if kind == 'fisher' and mixed:
            mean0 = np.average(x_q[~flags], axis=0, weights=weights[~flags])
            mean1 = np.average(x_q[flags], axis=0, weights=weights[flags])
            rhs = mean1 - mean0
            fit_x = x_q - np.where(flags[:, None], mean1, mean0)
        weighted = fit_x * np.sqrt(weights[:, None])
        for ridge, rank, penalty, vector in _ridge_directions(weighted, rhs, ridges, ranks):
            # Keeping the magnitude finite makes numerical artifacts in the dual
            # solve irrelevant to downstream score scale and steering directions.
            norm = float(np.linalg.norm(vector))
            direction = vector / norm if norm > 1e-12 else np.zeros_like(vector)
            raw = np.einsum('ij,j->i', centered, direction)
            location = float(np.sum(weights * raw))
            std = float(np.sqrt(np.sum(weights * (raw - location) ** 2)))
            if not np.isfinite(location) or not np.isfinite(std):
                raise ArithmeticError('Closed-form scores must be finite on the fit panel')
            probes[kind, ridge, rank] = Probe(kind, ridge, rank, direction, center,
                                              location, std if std > 1e-12 else 1.,
                                              mixed, valid, penalty)
    return probes


def fit_probe(x, correct, qids, *, kind='fisher', ridge=.1, rank=None):
    return fit_probe_grid(x, correct, qids, kinds=(kind,), ridges=(ridge,), ranks=(rank,))[kind, float(ridge), rank]


def spectral_weights(scores, beta, cap=2., scale=1000):
    """Pointwise exp weighting with a known, ballot-independent max integer mass."""
    scores = np.asarray(scores, dtype=float)
    if (not np.isfinite(scores).all() or not np.isfinite(beta) or beta < 0
            or not np.isfinite(cap) or cap <= 0 or not isinstance(scale, (int, np.integer)) or scale < 1
            or beta * cap + np.log(scale) >= 40.):
        raise ValueError('Scores, clipping, and integer scaling must define finite positive masses')
    weight = np.maximum(1, np.rint(scale * np.exp(beta * np.clip(scores, -cap, cap)))).astype(np.int64)
    max_weight = int(np.rint(scale * np.exp(beta * cap)))
    return weight, max_weight


class PrefixVote:
    """A live weighted plurality certificate for unknown future ballot masses."""

    def __init__(self, k, max_weight):
        if any(not isinstance(value, Integral) or isinstance(value, bool) or value < 1
               for value in (k, max_weight)):
            raise ValueError('Expected positive ballot budget and unseen-weight ceiling')
        self.remaining = int(k)
        self.max_weight = int(max_weight)
        self.totals = Counter()

    def add(self, answer, weight):
        if (self.remaining < 1 or not isinstance(weight, Integral) or isinstance(weight, bool)
                or not 1 <= weight <= self.max_weight):
            raise ValueError('Vote would violate the declared ballot budget or weight bound')
        self.remaining -= 1
        if answer not in ('', None):
            self.totals[answer] += int(weight)
        if not self.totals:
            return '' if not self.remaining else None
        leaders = self.totals.most_common(2)
        rival_mass = leaders[1][1] if len(leaders) > 1 else 0
        if not self.remaining or leaders[0][1] > rival_mass + self.remaining * self.max_weight:
            return leaders[0][0]
        return None


def grouped_vote(answers, correct, scores, *, beta, cap=2., scale=1000):
    """Replay dynamic prefix certification against full mass under a fixed slot tie order."""
    answers = np.asarray(answers, dtype=object)
    correct, scores = np.asarray(correct), np.asarray(scores, dtype=float)
    if (answers.ndim != 2 or min(answers.shape) < 1 or correct.shape != answers.shape
            or scores.shape != answers.shape or not np.isin(correct, (True, False)).all()):
        raise ValueError('Expected aligned [ballot, question] answers, flags, and scores')
    k, n = answers.shape
    weights, bound = spectral_weights(scores, beta, cap, scale)
    full, stopped = np.full(n, '', dtype=object), np.full(n, '', dtype=object)
    wins, calls = np.zeros(n, dtype=bool), np.full(n, k, dtype=int)
    for q, (labels, flags, mass) in enumerate(zip(answers.T, correct.T, weights.T)):
        totals, label_truth = Counter(), {}
        for label, flag, weight in zip(labels, flags, mass):
            if label in ('', None):
                if flag:
                    raise ValueError('An abstention cannot count as a correct vote')
                continue
            if label_truth.setdefault(label, bool(flag)) != flag:
                raise ValueError('A normalized answer has inconsistent correctness on the same question')
            totals[label] += int(weight)
        if totals:
            full[q] = totals.most_common(1)[0][0]
            wins[q] = label_truth[full[q]]
        online = PrefixVote(k, bound)
        for index, (label, weight) in enumerate(zip(labels, mass), 1):
            answer = online.add(label, int(weight))
            if answer is not None:
                stopped[q], calls[q] = answer, index
                break
    return {'winner': full, 'stopped_winner': stopped, 'wins': wins, 'coverage': correct.any(axis=0),
            'calls': calls, 'weights': weights, 'max_weight': bound, 'flips': int(np.sum(full != stopped))}
