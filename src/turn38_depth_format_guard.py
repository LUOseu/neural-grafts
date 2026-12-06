#!/usr/bin/env python3
"""Common native support-only format guard for the frozen Turn38 exports."""

import argparse
from pathlib import Path

from formal_discovery import atomic_json, digest, read_json
from turn37_data import SUPPORT_SHA,load_data
from turn38_zero_preempt_eval import ZeroEvaluator

BANK_SHA='ac0e2ac0f758ec0e617a8f3dba9a1cc2db475ef0698da10def956b81edbaea25'
TOLERANCE=2
LIMIT=1024


def failures(rows):
    return {'invalid_boxed':sum(not r['has_boxed'] for r in rows),
            'generation_cap':sum(r['finish_reason']=='length' for r in rows),
            'periodic_repetition':sum(r['periodic_repetition'] for r in rows)}


def run(args):
    if digest(args.support)!=SUPPORT_SHA or digest(args.bank)!=BANK_SHA or args.out.exists():
        raise ValueError('The common guard requires the exact isolated support partition and a fresh output')
    manifest=read_json(args.support)
    if set(manifest)!={'support','provenance'}:
        raise ValueError('The common guard requires a support-only export')
    bank=load_data(args.bank)
    ref={q['source_row_id']:q for q in manifest['support']}
    questions=[ref[row['source_row_id']] for row in bank['questions'] if row['split']=='calibration']
    if len(questions)!=24:
        raise ValueError('Wrong frozen support24')
    opts=read_json(args.arms)
    if next(iter(opts))!='base':
        raise ValueError('Guard needs a matched Base')
    args.lora=True
    engine=ZeroEvaluator(args,questions)
    atomic_json(args.out/'contract.json',{'bank_sha256':BANK_SHA,'support_sha256':SUPPORT_SHA,
                'calibration_qids':[q['source_row_id'] for q in questions],'dev_read':False,'locked_loaded':False,
                'arm_specs_sha256':digest(args.arms),'limit':LIMIT,'failure_delta_tolerance':TOLERANCE,
                'reused_support_postrefit_safety_only':True,'device':engine.metadata})
    stats={}
    release={}
    for arm,spec in opts.items():
        ckpt=engine.deploy(spec)
        x=engine.collect(arm,'greedy_support24',1,True,max_new=LIMIT)
        p=args.out/'arms'/f'{arm}.json'
        atomic_json(p,x|{'checkpoint':ckpt})
        if x['preemptions']!=0:
            raise ValueError('A nonzero-recompute guard does not qualify an arm')
        f=failures(x['rows'])
        delta={k:f[k]-(stats['base']['failures'][k] if stats else f[k]) for k in f}
        allowed=all(v<=TOLERANCE for v in delta.values())
        stats[arm]={'failures':f,'difference_vs_base':delta,'eligible':allowed,
                    'shutdown_or_refit_if_not_eligible':not allowed,'checkpoint':ckpt,
                    'wall_s':x['service_wall_s'],'receipt_sha256':digest(p),'preemptions':0}
        if allowed:
            release[arm]=spec
        print(arm, f, 'eligible_for_dev', allowed, flush=True)
    atomic_json(args.out/'summary.json',{'status':'COMPLETE','support_only':True,'arms':stats,
                                         'contract_sha256':digest(args.out/'contract.json')})
    atomic_json(args.out/'eligible_specs.json',release)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('model','support','bank','out','arms'):
        p.add_argument(f'--{name}',type=Path,required=True)
    p.add_argument('--gpu',type=int,required=True)
    run(p.parse_args())
