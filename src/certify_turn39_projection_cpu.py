#!/usr/bin/env python3
"""Independent fixed-feature CPU check of each merged q/v projection."""

import argparse
from pathlib import Path

from formal_discovery import atomic_json,read_json
from turn39_checkpoint_merge import MANIFEST,PATCH,file_sha256,tensor_sha256,verify_overlay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('overlay','cached-feature','out'):
        parser.add_argument(f'--{name}',type=Path,required=True)
    args = parser.parse_args()

    import torch
    from safetensors import safe_open

    directory = args.overlay.resolve(strict=True)
    proof, _ = verify_overlay(directory)
    receipt = read_json(args.cached_feature.parent/'summary.json')
    feature_hash = file_sha256(args.cached_feature)
    if feature_hash != receipt['receipts'][args.cached_feature.name]['sha256']:
        raise ValueError('Fixed probe features must belong to the archived support cache')
    ticket = torch.load(args.cached_feature,weights_only=True,map_location='cpu')
    slot = min(ticket['slots'])
    entry = ticket['slots'][slot]
    h = entry['h'][:4].contiguous()
    if h.dtype!=torch.bfloat16 or h.ndim!=2 or len(h)!=4:
        raise ValueError('Expected four original frozen support BF16 hidden rows')
    original = Path(proof['inputs']['base'])
    adapter = Path(proof['inputs']['adapter'])/'adapter_model.safetensors'
    if file_sha256(adapter)!=proof['inputs']['adapter_tensor_sha256']:
        raise ValueError('Dynamic q/v factor files changed after overlay creation')
    comparison = {}
    with torch.no_grad(),safe_open(adapter,framework='pt',device='cpu') as factors, safe_open(directory/PATCH,framework='pt',device='cpu') as patch:
        for key, details in proof['targets'].items():
            with safe_open(original/details['original_shard'],framework='pt',device='cpu') as f:
                old = f.get_tensor(key)
                merged = patch.get_tensor(key)
                if tensor_sha256(old)!=details['base_tensor_sha256'] or tensor_sha256(merged)!=details['merged_tensor_sha256']:
                    raise ValueError(f'Raw projection bytes changed at {key}')
                a,b = (factors.get_tensor(details[side]).float() for side in ('A','B'))
                fp = torch.nn.functional.linear
                dynamic = (fp(h,old).float() + details['coefficient']*fp(fp(h.float(),a),b)).to(torch.bfloat16)
                material = fp(h,merged)
                difference = material.float()-dynamic.float()
                if not torch.isfinite(difference).all():
                    raise ValueError(f'Nonfinite merge effect on fixed CPU probe {key}')
                comparison[key] = {'rmse':float(difference.square().mean().sqrt()),'max_abs':float(difference.abs().max()),
                                   'changed_out_elements':int((dynamic!=material).sum()),'out_elements':dynamic.numel()}
    atomic_json(args.out,{'status':'COMPLETE','scope':'Isolated q/v linear projections using four archived final-hidden BF16 support vectors as fixed inputs; no whole model inference.',
                          'source_row_id':ticket['source_row_id'],'slot':slot,'offsets':entry['positions'][:4],
                          'frozen_feature_receipt_sha256':feature_hash,'manifest_sha256':file_sha256(directory/MANIFEST),
                          'projections':comparison})


if __name__=='__main__':
    main()
