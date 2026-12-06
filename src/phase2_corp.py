#!/usr/bin/env python3
"""Shortlist-matched, single-decode CoRP-style consolidation for Countdown."""

import argparse
from pathlib import Path
import time

import numpy as np

from formal_discovery import Runtime, atomic_json, digest, read_json
from formal_serving import Arm, compare, evaluate


REFERENCE = 'https://arxiv.org/html/2605.31494v2#S4.SS1'


def softmax(values):
    x = np.asarray(values, dtype=np.float64)
    w = np.exp(x - x.max())
    return w / w.sum()


def _z(values):
    spread = values.std()
    return (values - values.mean()) / spread if spread > 1e-12 else np.zeros_like(values)


def compatibility_weights(rewards, dots, norm_sq, proposal_sq, beta, gamma_alignment, gamma_dispersion):
    dots, norm_sq = np.asarray(dots), np.asarray(norm_sq)
    if proposal_sq <= 0 or np.any(norm_sq <= 0):
        raise ValueError('Degenerate nominal perturbations cannot define compatibility')
    alignment = np.clip(dots / np.sqrt(norm_sq * proposal_sq), -1., 1.)
    dispersion = np.maximum(0, norm_sq - dots ** 2 / proposal_sq)
    weights = softmax(beta * np.asarray(rewards) + gamma_alignment * _z(alignment)
                      - gamma_dispersion * _z(dispersion))
    return weights, {'alignment': alignment.tolist(), 'dispersion': dispersion.tolist()}


def _summed_updates(updates, weights):
    acc = next(updates, None)
    if acc is None:
        raise ValueError('An empty shortlist cannot be merged')
    # Callers supply float32 Torch tensors or NumPy arrays which they own.
    acc *= float(weights[0])
    for update, weight in zip(updates, weights[1:]):
        update *= float(weight)
        acc += update
    return acc


def merged_weights(base, updates, weights, multiplier):
    return base + multiplier * _summed_updates((np.array(u, copy=True) for u in updates), weights)


def _worker_noise(parameter, seed, sigma):
    import torch

    generator = torch.Generator(device=parameter.device).manual_seed(int(seed))
    noise = torch.randn(parameter.shape, device=parameter.device, dtype=parameter.dtype, generator=generator)
    # Match the original discovery worker's BF16 noise generation and scaling.
    return noise.mul_(float(sigma)).float()


def worker_compatibility(worker, members, first):
    """vLLM callable RPC, retaining only one parameter's proposal and one replay at a time."""
    import torch

    dots = [0.] * len(members)
    norms = [0.] * len(members)
    proposal_sq = 0.
    count = 0
    with torch.no_grad():
        for name, p in worker.model_runner.model.named_parameters():
            if not worker._should_perturb(name):
                continue
            mean = _summed_updates((_worker_noise(p, *member) for member in members), first).reshape(-1)
            proposal_sq += torch.dot(mean, mean).item()
            for i, member in enumerate(members):
                update = _worker_noise(p, *member).reshape(-1)
                dots[i] += torch.dot(update, mean).item()
                norms[i] += torch.dot(update, update).item()
                del update
            count += p.numel()
            del mean
    return {'dots': dots, 'norm_sq': norms, 'proposal_sq': proposal_sq, 'n_elems': count}


def worker_direction_norm(worker, members, weights):
    import torch

    sq, count = 0., 0
    with torch.no_grad():
        for name, p in worker.model_runner.model.named_parameters():
            if worker._should_perturb(name):
                delta = _summed_updates((_worker_noise(p, *m) for m in members), weights).reshape(-1)
                sq += torch.dot(delta, delta).item()
                count += delta.numel()
                del delta
    if not count or sq <= 0:
        raise ValueError('Degenerate merge direction')
    return {'rms': (sq / count) ** .5, 'norm_sq': sq, 'n_elems': count}


def worker_apply(worker, members, weights, multiplier):
    import torch

    changed = 0
    with torch.no_grad():
        for name, p in worker.model_runner.model.named_parameters():
            if worker._should_perturb(name):
                delta = _summed_updates((_worker_noise(p, *m) for m in members), weights)
                delta.mul_(multiplier).add_(p)
                p.copy_(delta)
                changed += 1
                del delta
    torch.cuda.synchronize()
    return {'changed_tensors': changed}


def worker_exact_equal(worker):
    import torch

    ref = worker._ts_base_ref
    named = dict(worker.model_runner.model.named_parameters())
    return {'n_tensors': len(named), 'equal': set(named) == set(ref) and
            all(torch.equal(value, ref[key].to(device=value.device)) for key, value in named.items())}


def evaluate_radius(runtime, split, arm, ingress, members, weights, multiplier):
    started = time.perf_counter()
    applied = None
    try:
        if multiplier:
            applied = runtime.rpc(worker_apply, members, weights, multiplier)
            if not applied['changed_tensors']:
                raise ValueError('A nonzero merge changed no eligible tensors')
        preparation = time.perf_counter() - started
        measured = evaluate(runtime, split, arm, ingress, stream=3)
    finally:
        after = time.perf_counter()
        if multiplier:
            restored = runtime.rpc('ts_restore_base')
            audit = runtime.rpc(worker_exact_equal)
            if restored['restored'] != runtime.snapshot['n_tensors'] or not audit['equal']:
                raise RuntimeError('Exact BF16 restore audit failed')
    return measured | {'merge_apply_gpu_s': preparation if multiplier else 0.,
                       'restore_audit_gpu_s': time.perf_counter() - after if multiplier else 0.,
                       'multiplier': multiplier, 'exact_restoration_checked': bool(applied)}


def _gate(base, proposal):
    difference = np.asarray([float(p['correct']) - float(b['correct']) for b, p in zip(base, proposal)])
    rng = np.random.default_rng(7231)
    interval = (100 * np.quantile(rng.choice(difference, size=(3000, len(difference))).mean(axis=1),
                                  [.025, .975])).tolist()
    return {'paired_questions': len(difference), 'delta_pp': 100 * float(difference.mean()),
            'bootstrap_ci95_pp': interval, 'accepted': interval[0] > 0}


def run(args):
    as_paths = {name: args.run_dir / name for name in ('contract.json', 'split.json', 'discovery.json')}
    contract, split, discovery = [read_json(p) for p in as_paths.values()]
    chosen = discovery['primary']['candidates'][:args.shortlist]
    if len(chosen) < 2 or len(split['dev']) < 20 or any(len(r['reward']) != len(split['support']) for r in chosen):
        raise ValueError('Merge requires an aligned fully evaluated shortlist and disjoint dev')
    members = [[row['seed'], row['sigma']] for row in chosen]
    rewards = [row['reward_mean'] for row in chosen]
    args.out.mkdir(parents=True, exist_ok=True)
    config = {'inputs_sha256': {name: digest(path) for name, path in as_paths.items()},
              'worker_sha256': digest(Path(contract['official_checkout']) / 'utils/worker_extn.py'),
              'runner_sha256': digest(__file__), 'reference': REFERENCE, 'shortlist_ids': [r['id'] for r in chosen],
              'beta': args.beta, 'gamma_alignment': args.gamma_alignment, 'gamma_dispersion': args.gamma_dispersion,
              'radii': args.radii, 'ingress': args.ingress,
              'geometry': 'nominal dense BF16-sampled and scaled deltas, FP32 accumulation, one BF16 cast when applied',
              'validation': 'first half of fixed dev tunes radius; second half gates; locked test read afterwards'}
    path = args.out / 'settings.json'
    if config['worker_sha256'] != contract['worker_sha256']:
        raise ValueError('Worker differs from the scientific contract')
    if path.exists() and read_json(path) != config:
        raise ValueError('A different merge contract is already recorded')
    atomic_json(path, config)
    runtime = Runtime(contract, split)
    atomic_json(args.out / f'engine_setup_{time.time_ns()}.json', {'allocated_gpu_s': runtime.setup_s})
    geometry_path = args.out / 'geometry.json'
    if not geometry_path.exists():
        start = time.perf_counter()
        first = softmax(args.beta * np.asarray(rewards)).tolist()
        stats = runtime.rpc(worker_compatibility, members, first)
        weights, diagnostic = compatibility_weights(rewards, stats['dots'], stats['norm_sq'], stats['proposal_sq'],
                                                     args.beta, args.gamma_alignment, args.gamma_dispersion)
        norm = runtime.rpc(worker_direction_norm, members, weights.tolist())
        # One-particle radius reference is the median shortlist nominal RMS.
        reference_radius = float(np.median(np.sqrt(np.asarray(stats['norm_sq']) / stats['n_elems'])))
        atomic_json(geometry_path, {'first_weights': first, 'weights': weights.tolist(), 'diagnostics': diagnostic,
                                    'compatibility_stats': stats, 'direction_norm': norm,
                                    'reference_rms': reference_radius, 'setup_gpu_s': time.perf_counter() - start})
    geometry = read_json(geometry_path)
    arm = Arm('corp_one_decode', (None,), (1,), (0,), 0., 0)
    dev_paths = []
    for radius in (0., *args.radii):
        target = args.out / f'dev_radius_{radius:g}.json'
        if not target.exists():
            multiplier = radius * geometry['reference_rms'] / geometry['direction_norm']['rms']
            atomic_json(target, evaluate_radius(runtime, 'dev', arm, args.ingress, members, geometry['weights'], multiplier))
        dev_paths.append(target)
    dev = [read_json(record) for record in dev_paths]
    half = len(split['dev']) // 2
    idx = max(range(1, len(dev)), key=lambda i: (sum(q['correct'] for q in dev[i]['questions'][:half]), -args.radii[i-1]))
    gate = _gate(dev[0]['questions'][half:], dev[idx]['questions'][half:])
    offline = geometry['setup_gpu_s'] + sum(r['merge_apply_gpu_s'] + r['allocated_one_gpu_s'] for r in dev)
    info = {'candidate_radius_factor': args.radii[idx-1], 'gate': gate, 'nominal_multiplier': dev[idx]['multiplier'],
            'shared_discovery_gpu_s': discovery['primary']['allocated_gpu_s'], 'incremental_dev_and_geometry_gpu_s': offline}
    atomic_json(args.out / 'deployment_choice.json', info)
    candidates = {'corp_style_proposal': info['nominal_multiplier']}
    if not gate['accepted']:
        candidates['gated_base_fallback'] = 0.
    for name, multiplier in candidates.items():
        target = args.out / f'{name}.json'
        if not target.exists():
            verdict = evaluate_radius(runtime, 'test', arm, args.ingress, members, geometry['weights'], multiplier)
            atomic_json(target, verdict)
    proposal = read_json(args.out / 'corp_style_proposal.json')
    gated = proposal if gate['accepted'] else read_json(args.out / 'gated_base_fallback.json')
    tandem_path = args.run_dir / 'serving/tandem10_softmax_exact.json'
    if tandem_path.exists():
        tandem = read_json(tandem_path)
        if tandem['vote_identity']['flips'] != 0:
            raise ValueError('Cannot compare with an unaudited Tandem run')
        tandem_offline = discovery['primary']['allocated_gpu_s']
        info['vs_tandem'] = [compare('tandem10_softmax_exact', tandem, tandem_offline, name, measured,
                                     tandem_offline + offline + measured['merge_apply_gpu_s'], 1.) for name, measured in
                             (('corp_style_proposal', proposal), ('corp_style_gated', gated))]
    atomic_json(args.out / 'summary.json', info | {'test_proposal_accuracy_pct': proposal['accuracy_pct'],
                    'test_gated_accuracy_pct': gated['accuracy_pct'], 'one_decode_per_query': proposal['mean_calls'] == 1})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--shortlist', type=int, default=50)
    parser.add_argument('--beta', type=float, default=16.)
    parser.add_argument('--gamma-alignment', type=float, default=1.)
    parser.add_argument('--gamma-dispersion', type=float, default=1.)
    parser.add_argument('--radii', type=float, nargs='+', default=[.5, 1., 1.5])
    parser.add_argument('--ingress', type=int, default=16)
    options = parser.parse_args()
    if options.shortlist < 2 or options.ingress <= 0 or min(options.radii) <= 0 or len(set(options.radii)) != len(options.radii):
        parser.error('Expected at least two candidates, positive ingress and distinct positive radii')
    run(options)
