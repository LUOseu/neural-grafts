#!/usr/bin/env python3
"""Closed-form, full-vocabulary output controls for paired teacher-forced prefixes."""

from dataclasses import dataclass, field
import json
from numbers import Integral
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


FORMAT = 'forward_only_affine_rrr_v1'


@dataclass(frozen=True)
class OutputController:
    """Predict a centered logit displacement with fixed affine factors."""

    mean_hidden: np.ndarray
    mean_shift: np.ndarray
    left: np.ndarray
    right: np.ndarray
    fit_metadata: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)

    def __post_init__(self):
        if (self.mean_hidden.ndim != 1 or self.mean_shift.ndim != 1
                or self.left.ndim != 2 or self.right.ndim != 2
                or self.left.shape != (len(self.mean_hidden), self.right.shape[0])
                or self.right.shape[1] != len(self.mean_shift)
                or not len(self.mean_hidden) or not len(self.mean_shift)
                or any(not np.issubdtype(value.dtype, np.floating) or not np.isfinite(value).all()
                       for value in (self.mean_hidden, self.mean_shift, self.left, self.right))):
            raise ValueError('Invalid output-controller factors')

    @property
    def rank(self):
        return self.left.shape[1]

    def predict(self, hidden, scale=1.):
        """Apply to a batch of states, without accessing the deep teacher."""
        hidden = np.asarray(hidden)
        if hidden.ndim < 1 or hidden.shape[-1] != len(self.mean_hidden) or not np.isfinite(hidden).all():
            raise ValueError('Hidden states do not match the controller')
        _checked_scale(scale)
        conditional = (hidden - self.mean_hidden) @ self.left @ self.right
        return scale * (self.mean_shift + conditional)

    def rank_zero(self):
        return OutputController(self.mean_hidden, self.mean_shift, self.left[:, :0], self.right[:0],
                                self.fit_metadata | {'rank': 0}, self.provenance)

    def save(self, path, *, provenance=None, dtype=None):
        """Atomically store factors and JSON metadata without Python pickles."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        manifest = {'format': FORMAT, 'fit': self.fit_metadata,
                    'provenance': self.provenance if provenance is None else provenance}
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            try:
                np.savez(file, manifest=json.dumps(manifest, sort_keys=True, allow_nan=False),
                         **{name: np.asarray(getattr(self, name), dtype=dtype) for name in
                            ('mean_hidden', 'mean_shift', 'left', 'right')})
                file.flush()
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            manifest = json.loads(archive['manifest'].item())
            if manifest.get('format') != FORMAT:
                raise ValueError('Unknown output controller format')
            return cls(**{name: archive[name] for name in ('mean_hidden', 'mean_shift', 'left', 'right')},
                       fit_metadata=manifest['fit'], provenance=manifest['provenance'])


def _matrix_shape(value, label):
    shape = getattr(value, 'shape', ())
    if len(shape) != 2 or min(shape) < 1:
        raise ValueError(f'{label} must be a nonempty [position, feature] matrix')
    return shape


class PairedLogitShift:
    """Slice aligned base and intervened logits without writing another full matrix."""

    def __init__(self, base, intervened):
        self.shape = _matrix_shape(base, 'Base prefix logits')
        if _matrix_shape(intervened, 'Intervened prefix logits') != self.shape:
            raise ValueError('Base and intervened prefix logits are not aligned')
        self.base, self.intervened = base, intervened

    def __getitem__(self, item):
        return (np.asarray(self.intervened[item], dtype=np.float64)
                - np.asarray(self.base[item], dtype=np.float64))


class PredictedLogitShift:
    """Retain the small conditional coordinates and emit requested vocabulary blocks."""

    def __init__(self, controller, hidden):
        self.controller = controller
        hidden = np.asarray(hidden, dtype=np.float64)
        n, width = _matrix_shape(hidden, 'Held-out prefix hidden states')
        if width != len(controller.mean_hidden) or not np.isfinite(hidden).all():
            raise ValueError('Held-out states do not match the output controller')
        self.coordinates = (hidden-controller.mean_hidden)@controller.left
        self.shape = (n, len(controller.mean_shift))

    def __getitem__(self, item):
        rows, vocab = item if isinstance(item, tuple) else (item, slice(None))
        return self.controller.mean_shift[vocab] + self.coordinates[rows]@self.controller.right[:, vocab]


def _question_weights(question_ids, rows, position_weights=None):
    if question_ids is None and position_weights is None:
        return np.full(rows, 1./rows), rows
    qids = np.arange(rows) if question_ids is None else np.asarray(question_ids)
    if qids.shape != (rows,) or (qids.dtype.kind in 'fc' and not np.isfinite(qids).all()):
        raise ValueError('Each position needs one valid question ID')
    _, groups, counts = np.unique(qids, return_inverse=True, return_counts=True)
    if position_weights is None:
        return 1. / (len(counts) * counts[groups]), len(counts)
    relative = np.asarray(position_weights,dtype=np.float64)
    if relative.shape != (rows,) or not np.isfinite(relative).all() or np.any(relative<=0):
        raise ValueError('Each position weight must be finite and positive')
    mass=np.bincount(groups,weights=relative,minlength=len(counts))
    return relative / (len(counts)*mass[groups]), len(counts)


def entropy_position_weights(base_logits,question_ids,*,temperature=.6,maximum=4.,batch=32):
    """Bound relative weights using the full-vocabulary entropy midrank inside each question."""
    n,_=_matrix_shape(base_logits,'Base logits')
    qids=np.asarray(question_ids)
    if (qids.shape!=(n,) or not np.isfinite(temperature) or temperature<=0 or
            not np.isfinite(maximum) or maximum<1 or not isinstance(batch,Integral) or batch<1):
        raise ValueError('Invalid entropy weighting inputs')
    entropy=np.empty(n,dtype=np.float64)
    for start in range(0,n,batch):
        part=slice(start,min(n,start+batch))
        logits=np.asarray(base_logits[part],dtype=np.float64)
        if not np.isfinite(logits).all():
            raise ValueError('Nonfinite support logits for entropy weights')
        lp=_logdist(logits/temperature)
        entropy[part]=-(np.exp(lp)*lp).sum(axis=1)
    result=np.ones(n,dtype=np.float64)
    for q in np.unique(qids):
        indices=np.flatnonzero(qids==q)
        _,inv,counts=np.unique(entropy[indices],return_inverse=True,return_counts=True)
        ranks=np.cumsum(counts)-(counts+1)/2
        result[indices]=1+(maximum-1)*ranks[inv]/max(len(indices)-1,1)
    return result


def _columns(source, region, rows, anchor):
    block = np.asarray(source[:, region], dtype=np.float64)
    if block.shape != (rows, region.stop - region.start) or not np.isfinite(block).all():
        raise ValueError('Nonfinite or malformed paired logit shift')
    return block - anchor


def _triangular_solve(matrix, b, *, lower):
    # SciPy avoids refactorizing the triangular system on production hosts.
    try:
        from scipy.linalg import solve_triangular
    except ImportError:
        return np.linalg.solve(matrix, b)
    return solve_triangular(matrix, b, lower=lower, check_finite=False)


def fit_output_control(hidden, logit_shift, question_ids, *, ridge=.1, rank=8, vocab_block=2048,
                       position_weights=None):
    """Fit weighted ridge reduced-rank regression using full vocabulary blocks.

    Each question has equal total mass, even with relative position weights.
    The absolute ridge penalty is applied
    after normalizing the total position weight to one. `logit_shift` can be an
    ndarray, memory map, or a sliceable data source exposing `shape`. Only
    vocabulary-sized intercepts and low-rank factors are retained at deployment.
    """
    hidden = np.asarray(hidden, dtype=np.float64)
    n, d = _matrix_shape(hidden, 'Hidden states')
    rows, vocab = _matrix_shape(logit_shift, 'Logit displacement')
    limit = min(d, vocab - 1)
    if (rows != n or not np.isfinite(hidden).all() or not np.isfinite(ridge) or ridge <= 0
            or not isinstance(rank, Integral) or isinstance(rank, bool) or not 0 <= rank <= limit
            or not isinstance(vocab_block, Integral) or isinstance(vocab_block, bool) or vocab_block < 1):
        raise ValueError('Invalid paired dataset, ridge, rank, or vocabulary block size')
    weight, questions = _question_weights(question_ids, n, position_weights)
    mean_hidden = np.einsum('n,nd->d', weight, hidden)
    # Subtract a per-position scalar before accumulating to remove large gauges early.
    anchor = np.asarray(logit_shift[:, :1], dtype=np.float64).copy()
    if anchor.shape != (n, 1) or not np.isfinite(anchor).all():
        raise ValueError('The full vocabulary source has an invalid first column')
    blocks = [slice(i, min(i + vocab_block, vocab)) for i in range(0, vocab, vocab_block)]
    mean_shift = np.empty(vocab, dtype=np.float64)
    if rank:
        centered = hidden - mean_hidden
        x = centered * np.sqrt(weight[:, None])
        ridge_gram = x.T @ x
        ridge_gram.flat[::d+1] += ridge
        lower = np.linalg.cholesky(ridge_gram)
        design = _triangular_solve(lower, x.T, lower=True) * np.sqrt(weight)
        # Ensure the cross-moment removes the affine mean even under rounding.
        design -= design.sum(axis=1, keepdims=True) * weight
        gram = np.zeros((d, d), dtype=np.float64)
        column_total = np.zeros(d, dtype=np.float64)
    for block in blocks:
        shift = _columns(logit_shift, block, n, anchor)
        mean_shift[block] = np.einsum('n,nv->v', weight, shift)
        if rank:
            whitened_cross = design @ shift
            gram += whitened_cross @ whitened_cross.T
            column_total += whitened_cross.sum(axis=1)
    mean_shift -= mean_shift.mean()
    if rank:
        # Right-multiplying S by the vocabulary centering projection removes each row's logit gauge.
        gram -= np.outer(column_total, column_total) / vocab
        eigvals, basis = np.linalg.eigh(gram)
        basis = basis[:, -rank:][:, ::-1]
        signs = np.sign(basis[np.argmax(np.abs(basis), axis=0), np.arange(rank)])
        basis *= signs
        left = _triangular_solve(lower.T, basis, lower=False)
        projected_design = basis.T @ design
        right = np.empty((rank, vocab), dtype=np.float64)
        for block in blocks:
            right[:, block] = projected_design @ _columns(logit_shift, block, n, anchor)
        right -= right.mean(axis=1, keepdims=True)
        singular_values = np.sqrt(np.maximum(eigvals[-rank:][::-1], 0.)).tolist()
    else:
        left, right, singular_values = np.empty((d, 0)), np.empty((0, vocab)), []
    info = {'rank': int(rank), 'ridge': float(ridge), 'positions': n, 'questions': questions,
            'hidden_width': d, 'vocab_width': vocab, 'vocab_block': int(vocab_block),
            'top_whitened_singular_values': singular_values, 'question_weighting': 'equal_total_mass_per_question',
            'position_weighting':'uniform' if position_weights is None else 'provided_within_question_relative_mass'}
    return OutputController(mean_hidden, mean_shift, left, right, info)


def random_bias(vocab, seed):
    """One seeded Gaussian bias vector to reuse across all positions and inputs."""
    if not isinstance(vocab, Integral) or isinstance(vocab, bool) or vocab < 2:
        raise ValueError('A persistent random bias requires a vocabulary of at least two tokens')
    result = np.random.default_rng(seed).standard_normal(vocab)
    return result - result.mean()


def _checked_scale(scale):
    if not np.isfinite(scale) or scale < 0:
        raise ValueError('Output scale must be finite and nonnegative')
    return float(scale)


def _check_prefixes(base, teacher, controller, question_ids, temperature, batch):
    n, vocab = _matrix_shape(base, 'Base logit')
    if (_matrix_shape(teacher, 'Deep intervention shift') != (n, vocab)
            or _matrix_shape(controller, 'Controller shift') != (n, vocab)
            or not np.isfinite(temperature) or temperature <= 0
            or not isinstance(batch, Integral) or isinstance(batch, bool) or batch < 1):
        raise ValueError('Invalid paired full-vocabulary prefixes or KL configuration')
    weights, questions = _question_weights(question_ids, n)
    return n, weights, questions


def _prefix_blocks(base, teacher, controller, n, temperature, batch):
    for start in range(0, n, batch):
        part = slice(start, min(n, start+batch))
        arrays = [np.asarray(src[part], dtype=np.float64) for src in (base, teacher, controller)]
        if any(a.shape != (part.stop - part.start, base.shape[1]) or not np.isfinite(a).all() for a in arrays):
            raise ValueError('Nonfinite or malformed prefix logits')
        yield part, *(a / temperature for a in arrays)


def _logdist(scores):
    centered = scores - scores.max(axis=1, keepdims=True)
    return centered - np.log(np.exp(centered).sum(axis=1, keepdims=True))


def _kl_rows(log_p, log_q):
    return np.maximum(np.sum(np.exp(log_p)*(log_p-log_q), axis=1), 0.)


def prefix_metrics(base_logits, deep_shift, predicted_shift, question_ids=None, *,
                   scale=1., temperature=1., batch=16):
    """Question-weighted KL and displacement fit, measured before top-p truncation."""
    scale = _checked_scale(scale)
    n, weights, questions = _check_prefixes(base_logits, deep_shift, predicted_shift, question_ids, temperature, batch)
    kl_totals = np.zeros(3, dtype=np.float64)
    target_sq, error_sq = 0., 0.
    deep_flips, control_flips, recovered, changed_agreement = 0, 0, 0, 0.
    for part, base, deep, controller in _prefix_blocks(base_logits, deep_shift, predicted_shift, n, temperature, batch):
        teacher_logits, control_logits = base+deep, base+scale*controller
        p, q, r = (_logdist(scores) for scores in (base, teacher_logits, control_logits))
        w = weights[part]
        kl_totals += [_kl_rows(p, q)@w, _kl_rows(p, r)@w, _kl_rows(q, r)@w]
        main, edited, reduced = (scores.argmax(axis=1) for scores in (base, teacher_logits, control_logits))
        changed = main != edited
        match = changed & (reduced == edited)
        deep_flips += np.count_nonzero(changed)
        control_flips += np.count_nonzero(main != reduced)
        recovered += np.count_nonzero(match)
        changed_agreement += float(w@match)
        target = deep - deep.mean(axis=1, keepdims=True)
        error = target - scale*(controller - controller.mean(axis=1, keepdims=True))
        target_sq += float(np.mean(target**2, axis=1)@w)
        error_sq += float(np.mean(error**2, axis=1)@w)
    return {'positions': n, 'questions': questions, 'temperature': float(temperature), 'scale': scale,
            'base_to_deep_kl': float(kl_totals[0]), 'base_to_controller_kl': float(kl_totals[1]),
            'deep_to_controller_kl': float(kl_totals[2]), 'centered_shift_rmse': float(np.sqrt(error_sq))*temperature,
            'relative_shift_rmse': float(np.sqrt(error_sq/target_sq)) if target_sq else None,
            'deep_argmax_flips': int(deep_flips), 'controller_argmax_flips': int(control_flips),
            'deep_flips_recovered': int(recovered), 'deep_flip_recovery_fraction': recovered/deep_flips if deep_flips else None,
            'question_weighted_recovered_flip_mass': changed_agreement}


def matched_scale(base_logits, deep_shift, predicted_shift, question_ids=None, *, max_scale=8.,
                  temperature=1., batch=16, tolerance=1e-8, steps=30):
    """Match KL(base||deep) by a single controller scale in the declared interval.

    Forward KL from the base is monotone nondecreasing with nonnegative scale.
    Matching uses the full vocabulary before top-p and returns an explicit flag
    when the declared range cannot attain the target.
    """
    max_scale = _checked_scale(max_scale)
    if (not np.isfinite(tolerance) or tolerance <= 0 or not isinstance(steps, Integral) or steps < 1):
        raise ValueError('Invalid KL match tolerance or step limit')
    n, weights, _ = _check_prefixes(base_logits, deep_shift, predicted_shift, question_ids, temperature, batch)

    def evaluate(scale, with_target=False):
        candidate_kl, target_kl = 0., 0.
        for part, base, deep, controller in _prefix_blocks(base_logits, deep_shift, predicted_shift, n, temperature, batch):
            p = _logdist(base)
            candidate_kl += float(_kl_rows(p, _logdist(base+scale*controller))@weights[part])
            if with_target:
                target_kl += float(_kl_rows(p, _logdist(base+deep))@weights[part])
        return candidate_kl, target_kl

    ceiling, target = evaluate(max_scale, with_target=True)
    lo, hi = 0., max_scale
    if target <= tolerance:
        scale, value = 0., 0.
    elif target >= ceiling:
        scale, value = max_scale, ceiling
    else:
        for _ in range(steps):
            scale = (lo+hi)/2
            value, _ = evaluate(scale)
            if abs(value-target) <= tolerance:
                break
            if value < target:
                lo = scale
            else:
                hi = scale
    return {'scale': scale, 'matched': abs(value-target) <= tolerance, 'target_kl': target,
            'controller_kl': value, 'max_scale': max_scale, 'temperature': float(temperature)}
