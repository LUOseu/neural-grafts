#!/usr/bin/env python3
"""Measure the sealed Turn43 Last14 step-15 policy on GPU2 MATH L5 Dev64."""

import argparse
from pathlib import Path

from formal_discovery import atomic_json, digest, read_json
from turn38_zero_preempt_eval import UUIDS
from turn39_merged_eval import run
from turn40_checkpoint_merge import staged_overlay
from turn40_math_audit import validation_receipt
from turn41_merge import merge_gate
from turn43_fit_audit import read_fit
from turn43_math_eval import SEEDS
from turn43_probe_audit import compare, read_arm


PROFILE='turn44_m14_replay'
TARGET='last14_step015'


def cells(profile, arm):
    if profile!=PROFILE or arm not in ('base',TARGET):
        raise ValueError('Replay must use the declared step-15 or Base arm')
    return [(seed,k,False) for seed in SEEDS for k in (8,12)]


def prepare(source, out, model, support):
    fit=source/'math/fit/last14'
    anchor=read_arm(source/'checkpoint_probe','base')
    provenance,_,_=read_fit(fit,'math','last14',support)
    mid=provenance['midpoint']
    if mid['role']!='midpoint_only' or mid['step']!=15:
        raise ValueError('Replay requires the designated step-15 checkpoint')
    folder=out/'merged'
    proof=staged_overlay(model,fit/mid['path']/'peft',folder,'last14')
    keys={'adapter_config_sha256':'peft/adapter_config.json','adapter_tensor_sha256':'peft/adapter_model.safetensors'}
    if any(proof['inputs'][key]!=mid['files_sha256'][file] for key,file in keys.items()):
        raise ValueError('The Last14 overlay is detached from its exact midway adapter')
    atomic_json(out/'source.json',{'status':'COMPLETE','checkpoint_role':'midpoint_only','checkpoint_step':15,
                'fit_summary_sha256':provenance['fit_summary_sha256'],'midpoint':mid,
                'overlay_manifest_sha256':digest(folder/'overlay_manifest.json'),
                'rounding_to_delta_rms':merge_gate(proof['targets'])['rounding_to_delta_rms'],
                'base_contracts_sha256':anchor['contracts_sha256']})


def audit(source, out, fresh_base=False):
    proof=read_json(out/'source.json')
    trial=validation_receipt(out/'eval'/TARGET,PROFILE,TARGET,cells)
    if (trial['device']['gpu_uuid']!=UUIDS[2] or trial['overlay_manifest_sha256']!=proof['overlay_manifest_sha256']
            or digest(out/'merged/overlay_manifest.json')!=proof['overlay_manifest_sha256']):
        raise ValueError('Replay changed its GPU2 or exact midpoint overlay')
    if fresh_base:
        anchor=validation_receipt(out/'eval/base',PROFILE,'base',cells)
        if anchor['overlay_manifest_sha256'] is not None:
            raise ValueError('Fresh replay comparator is not the frozen Base')
    else:
        anchor=read_arm(source/'checkpoint_probe','base')
        if anchor['contracts_sha256']!=proof['base_contracts_sha256']:
            raise ValueError('Sealed GPU2 Base changed')
    if trial['device']!=anchor['device']:
        if fresh_base:
            raise ValueError('Fresh same-card comparator changed the native engine config')
        return 3
    effects=compare(trial['metrics'],anchor['metrics'],SEEDS)
    atomic_json(out/'audited_summary.json',{'status':'COMPLETE','task':'math','gpu':2,'test_used':False,
                'checkpoint_role':'midpoint_only','checkpoint_step':15,'source':proof,'seeds':list(SEEDS),
                'base_reuse':'Turn43 exact same-device native contract' if not fresh_base else 'Turn44 fresh',
                'arms':{'base':anchor,TARGET:trial},'paired_vs_base':effects})
    return 0


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('prepare','measure','audit'))
    for key in ('source','out','model','support','dev','certificate'):
        parser.add_argument(f'--{key}',type=Path)
    parser.add_argument('--arm',choices=('base',TARGET),default=TARGET)
    parser.add_argument('--fresh-base',action='store_true')
    args=parser.parse_args()
    if args.phase=='prepare':
        prepare(args.source,args.out,args.model,args.support)
    elif args.phase=='audit':
        raise SystemExit(audit(args.source,args.out,args.fresh_base))
    else:
        args.exit=None
        args.profile=PROFILE
        args.gpu=2
        run(args,plan_fn=cells)
