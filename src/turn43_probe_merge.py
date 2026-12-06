#!/usr/bin/env python3
"""Bind GPU2 checkpoint probes to exact Turn42 source receipts."""

import argparse
from pathlib import Path

from formal_discovery import atomic_json, digest, read_json
from turn39_checkpoint_merge import verify_overlay
from turn40_checkpoint_merge import staged_overlay
from turn41_merge import merge_gate
from turn42_eval_audit import bound_checkpoint
from turn42_merge import terminal_fit


CHECKPOINTS = ('last4_step015','full_step015','last4_step030','full_step030')


def prepare(arm, source, out, base, support):
    depth, name = arm.split('_')
    fit = source/'fit'/depth
    fit_proof, summary, adapter = terminal_fit(fit,'math',depth,support)
    if summary['status']!='COMPLETE' or adapter is None:
        raise ValueError('Turn42 probe needs a complete fit with both immutable checkpoints')
    mid = fit_proof['midpoint']
    if name=='step015':
        if mid['role']!='midpoint_only' or mid['step']!=15:
            raise ValueError('Checkpoint probe must use exactly step 15')
        adapter = fit/mid['path']/'peft'
        expected = (mid['files_sha256']['peft/adapter_model.safetensors'],
                    mid['files_sha256']['peft/adapter_config.json'])
        folder = out/'merged'/arm
        staged_overlay(base,adapter,folder,depth)
    else:
        _, merge = bound_checkpoint(source,depth)
        folder = source/'merged'/depth
        if digest(folder/'overlay_manifest.json')!=merge['overlay_manifest_sha256']:
            raise ValueError('Reused Turn42 terminal overlay changed')
        expected = (fit_proof['adapter_tensor_sha256'],fit_proof['adapter_config_sha256'])
    proof,_ = verify_overlay(folder)
    data=proof['inputs']
    if (Path(data['adapter']).resolve()!=adapter.resolve() or Path(data['base']).resolve()!=base.resolve()
            or (data['adapter_tensor_sha256'],data['adapter_config_sha256'])!=expected
            or data['depth']!=depth or data['scale_multiplier']!=1.):
        raise ValueError('Probe overlay targets are not the exact designated Turn42 checkpoint')
    details = merge_gate(proof['targets'])
    receipt={'status':'COMPLETE','arm':arm,'source_fit_summary_sha256':fit_proof['fit_summary_sha256'],
             'checkpoint_step':15 if name=='step015' else 30,
             'checkpoint_role':'midpoint_only' if name=='step015' else 'terminal',
             'overlay_path':str(folder),'overlay_manifest_sha256':digest(folder/'overlay_manifest.json'),
             'rounding_to_delta_rms':details['rounding_to_delta_rms'],'rounding_rule':'reporting_only',
             'adapter_tensor_sha256':expected[0],'adapter_config_sha256':expected[1]}
    if name=='step015':
        receipt['midpoint_manifest_sha256']=mid['manifest_sha256']
    atomic_json(out/'sources'/f'{arm}.json',receipt)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm',choices=CHECKPOINTS,required=True)
    for key in ('source','out','base','support'):
        parser.add_argument(f'--{key}',type=Path,required=True)
    args=parser.parse_args()
    prepare(args.arm,args.source,args.out,args.base,args.support)
