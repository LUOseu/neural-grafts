"""Deterministic sparse layer selection, first-step parity, and physical BF16 merge."""

from decimal import Decimal, ROUND_HALF_UP
from functools import partial
import hashlib
import json
import math
from pathlib import Path

from formal_discovery import atomic_json, digest, read_json
from turn39_checkpoint_merge import staged_overlay
from turn40_checkpoint_merge import adapter_plan, parse_key


def choose_layers(spectrum, k=8):
    rows = spectrum['layers']
    if sorted(x['layer'] for x in rows) != list(range(len(rows))) or not 0 < k <= len(rows):
        raise ValueError('Expected one contiguous, complete layer inventory')
    if any(not math.isfinite(x['squared_norm']) or x['squared_norm'] < 0 for x in rows):
        raise ValueError('Invalid gradient energy')
    total = math.fsum(x['squared_norm'] for x in rows)
    if not total or not math.isclose(total, spectrum['total_squared_norm'], rel_tol=1e-8):
        raise ValueError('Missing or inconsistent total gradient energy')
    top = sorted(rows, key=lambda x: (-x['squared_norm'], x['layer']))[:k]
    return tuple(sorted(x['layer'] for x in top)), math.fsum(x['squared_norm'] for x in top) / total


def energy_lr(e, *, llama=False):
    if not 0 < e <= 1:
        raise ValueError('Expected a captured energy fraction')
    ratio = 1.e-4 / math.sqrt(e)
    if llama:
        return min(2.e-4, .85 * ratio)
    rounded = float(Decimal(str(ratio)).quantize(Decimal('0.00001'), rounding=ROUND_HALF_UP))
    return min(2.e-4, max(1.e-4, rounded)) * (.85 if e > .45 else 1.)


def sparse_overlay(base,adapter,out,layers):
    layers=tuple(layers)
    if len(layers)!=8 or tuple(sorted(set(layers)))!=layers:
        raise ValueError('Expected the exact sorted eight-layer mask')
    return staged_overlay(base,adapter,out,'top8',plan_builder=partial(adapter_plan,explicit_layers=layers),
                          allowed_model_types=('qwen2','llama'))


def batch_sha(questions,tickets):
    case=[questions,[(t.prompt,t.tokens,t.reward,t.finish_reason) for t in tickets]]
    return hashlib.sha256(json.dumps(case,separators=(',',':')).encode()).hexdigest()


def save_gradient_reference(out,train,scope,trajectory_sha):
    from safetensors.torch import save_file

    weights=out/'gradient_reference.safetensors'
    save_file({f'{kind}:{name}':tensor.detach().cpu().contiguous()
               for name,p in train.items() for kind,tensor in (('init',p),('grad',p.grad))},str(weights))
    atomic_json(out/'gradient_reference.json',scope | {'weights_sha256':digest(weights),'batch_sha256':trajectory_sha,
                'spectrum_sha256':digest(out/'gradient_spectrum.json'),'contract_sha256':digest(out/'contract.json')})


def load_gradient_reference(weights,train,scope):
    import torch
    from safetensors import safe_open

    weights=Path(weights)
    proof=read_json(weights.with_suffix('.json'))
    if (any(proof.get(k)!=v for k,v in scope.items()) or proof['weights_sha256']!=digest(weights)
            or proof['contract_sha256']!=digest(weights.parent/'contract.json')
            or proof['spectrum_sha256']!=digest(weights.parent/'gradient_spectrum.json')):
        raise ValueError('Unsealed or incompatible first-step gradient reference')
    grads={}
    with safe_open(weights,framework='pt',device='cpu') as archive, torch.no_grad():
        for name,param in train.items():
            init=archive.get_tensor(f'init:{name}')
            grad=archive.get_tensor(f'grad:{name}')
            if (init.shape!=param.shape or init.dtype!=param.dtype or grad.shape!=param.shape
                    or not torch.isfinite(init).all() or not torch.isfinite(grad).all()):
                raise ValueError(f'Incompatible reference adapter {name}')
            if parse_key(name)[1]=='B' and torch.count_nonzero(init):
                raise ValueError('Expected zero-initialized LoRA B')
            param.copy_(init)
            grads[name]=grad
    return proof,grads


def gradient_parity(train,reference):
    import torch

    layers={}
    for name,param in train.items():
        if param.grad is None:
            raise ValueError(f'Missing selected gradient: {name}')
        actual=param.grad.detach().float().cpu()
        expected=reference[name].float()
        if not torch.isfinite(actual).all():
            raise ValueError(f'Nonfinite gradient: {name}')
        layer=parse_key(name)[2]
        diff,norm=layers.get(layer,(0.,0.))
        layers[layer]=(diff+float((actual-expected).square().sum()),norm+float(expected.square().sum()))
    relative=math.sqrt(sum(d for d,_ in layers.values())/max(sum(n for _,n in layers.values()),1.e-24))
    by_layer={str(k):math.sqrt(d/max(n,1.e-24)) for k,(d,n) in layers.items()}
    return {'relative_l2':relative,'layer_relative_l2':by_layer,'aggregate_limit':.04,'per_layer_limit':.08,
            'passed':relative<=.04 and all(v<=.08 for v in by_layer.values())}
