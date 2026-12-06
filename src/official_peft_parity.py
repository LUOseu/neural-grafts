#!/usr/bin/env python3
"""Verify official unmerged PEFT using the frozen reference down/up matrices."""

import argparse
from pathlib import Path

import numpy as np

from formal_discovery import atomic_json
from intervention_runtime import InterventionRuntime, ProjectionDelta
from level5_dev import TEMPERATURE, runtime
from level5_dev_handoff import archive
from level5_teachers import load_teacher
from output_control_fit import _kl_rows, _logdist

PEFT_COMMIT = '3c7b6e7f0252cb18386d86b056a9b100a8160792'
ADAPTER = 'frozen'


def with_official_adapter(model, components):
    import peft
    import torch

    if peft.__version__ != '0.15.2':
        raise ValueError(f'Expected the pinned PEFT 0.15.2, found {peft.__version__}')
    names = set(components)
    ranks = {int(delta.down.shape[0]) for delta in components.values()}
    if not names or len(ranks) != 1:
        raise ValueError('One nonempty rank is required for the frozen LoRA factors')
    rank = ranks.pop()
    for name, delta in components.items():
        module = model.get_submodule(name)
        if (not isinstance(module, torch.nn.Linear) or delta.down.shape != (rank, module.in_features) or
                delta.up.shape != (module.out_features, rank) or not np.isfinite(delta.scale)):
            raise ValueError(f'Inconsistent frozen factors at {name}')
    config = peft.LoraConfig(r=rank, lora_alpha=rank, lora_dropout=0., bias='none',
                             target_modules=list(sorted(names)), init_lora_weights=False)
    wrapped = peft.get_peft_model(model, config, adapter_name=ADAPTER, autocast_adapter_dtype=False)
    layers = {}
    with torch.no_grad():
        for name, delta in sorted(components.items()):
            layer = wrapped.get_base_model().get_submodule(name)
            down, up = (getattr(layer, key)[ADAPTER].weight for key in ('lora_A', 'lora_B'))
            down.copy_(torch.as_tensor(delta.down, device=down.device, dtype=down.dtype))
            up.copy_(torch.as_tensor(delta.up, device=up.device, dtype=up.dtype))
            layer.scaling[ADAPTER] = float(delta.scale)
            layers[name] = {'rank': rank, 'scale': float(layer.scaling[ADAPTER]),
                            'dtype': str(down.dtype), 'merged': bool(layer.merged)}
    wrapped.eval()
    return wrapped, layers


def compare(base, hooked, disabled, peft):
    diff = peft.astype(np.float64) - hooked
    lp = _logdist(hooked.astype(np.float64) / TEMPERATURE)
    lq = _logdist(peft.astype(np.float64) / TEMPERATURE)
    kl = float(np.mean(_kl_rows(lp, lq)))
    token_diff = int(np.count_nonzero(hooked.argmax(axis=1) != peft.argmax(axis=1)))
    base_diff = int(np.count_nonzero(base != disabled))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    return {'positions': int(len(base)), 'argmax_mismatches': token_diff,
            'base_disabled_different_logits': base_diff, 'hook_to_peft_kl': kl,
            'peft_minus_hook_rmse': rmse, 'peft_minus_hook_max_abs': float(np.max(np.abs(diff))),
            'bitwise_logit_match': bool(np.array_equal(peft, hooked)),
            'passed': bool(base_diff == 0 and token_diff == 0 and kl <= 1e-5 and rmse <= .01)}


def toy():
    import torch
    from types import SimpleNamespace

    torch.manual_seed(4001)
    model = torch.nn.Sequential(torch.nn.Linear(12, 19, bias=False))
    data = torch.randn(7, 12)
    rng = np.random.default_rng(4001)
    delta = ProjectionDelta(rng.normal(size=(4, 12)), rng.normal(size=(19, 4)), .37)
    with torch.inference_mode():
        base = model(data).cpu().numpy()
        ref = InterventionRuntime._attach_projection(SimpleNamespace(torch=torch, device='cpu'), model[0], delta)
        hooked = model(data).cpu().numpy()
        ref.remove()
        wrapped, layers = with_official_adapter(model, {'0': delta})
        peft = wrapped(data).cpu().numpy()
        with wrapped.disable_adapter():
            off = wrapped(data).cpu().numpy()
    return compare(base, hooked, off, peft) | {'layers': layers, 'scope': 'CPU small linear parity'}


def actual(args):
    import torch

    subject, dev, support, _, audit, provenance = archive(args)
    action, _ = load_teacher(subject)
    engine = runtime(args, dev, support)
    # One deterministic audit position from each of 16 distinct development questions.
    by_question = {}
    for q, tokens, indices in audit:
        by_question.setdefault(q, (q, tokens, [indices[len(indices) // 2]]))
    positions = list(by_question.values())[:16]
    reference = engine.matched_prefixes('dev', positions, **action)
    with torch.no_grad():
        wrapped, layers = with_official_adapter(engine.model, action['lowrank'])
        peft = engine.matched_prefixes('dev', positions)['base_logits']
        with wrapped.disable_adapter():
            disabled = engine.matched_prefixes('dev', positions)['base_logits']
    return compare(reference['base_logits'], reference['treatment_logits'], disabled, peft) | {
        'layers': layers, 'scope': 'Qwen2.5-7B-Instruct, frozen dev positions only',
        'teacher_sha256': provenance['teacher_sha256'],
        'dev_manifest_sha256': provenance['dev_manifest_sha256'], 'gpu': torch.cuda.get_device_name(0)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--toy', action='store_true')
    for name in ('model', 'checkout', 'dev-manifest', 'support-manifest', 'results', 'out'):
        parser.add_argument(f'--{name}', type=Path)
    args = parser.parse_args()
    if not args.toy and not all(getattr(args, name) for name in
            ('model', 'checkout', 'dev_manifest', 'support_manifest', 'results', 'out')):
        parser.error('Frozen model, dev/support exports and output path are required outside --toy')
    args.role = 'lora'
    summary = (toy() if args.toy else actual(args)) | {'peft_version': '0.15.2', 'peft_commit': PEFT_COMMIT}
    if args.out:
        atomic_json(args.out, summary)
    print(summary)
    return 0 if summary['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
