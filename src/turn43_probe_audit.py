#!/usr/bin/env python3
"""Recompute paired GPU2 MATH checkpoint comparisons from sealed native responses."""

import argparse
from pathlib import Path

from blackbox_factorial import paired
from formal_discovery import atomic_json, digest, read_json
from turn38_zero_preempt_eval import UUIDS
from turn39_math_audit import cluster_seeds
from turn40_math_audit import validation_receipt
from turn43_math_eval import SEEDS, THIRD, cells
from turn43_probe_merge import CHECKPOINTS


def read_arm(root, arm, early=False):
    profiles = (('third',) if early else ('third','first_two')) if arm in ('base','full_step030') else ('turn43',)
    values = [validation_receipt(root/'eval'/arm/profile,profile,arm,cells) for profile in profiles]
    expected = None
    proof = None
    if arm!='base':
        source = root/'sources'/f'{arm}.json'
        proof = read_json(source)
        expected = proof['overlay_manifest_sha256']
        manifest = Path(proof['overlay_path'])/'overlay_manifest.json'
        if (proof['status']!='COMPLETE' or proof['arm']!=arm or digest(manifest)!=expected
                or proof['checkpoint_role']!=('midpoint_only' if arm.endswith('015') else 'terminal')):
            raise ValueError('A checkpoint source receipt changed')
        proof = proof | {'source_receipt_sha256':digest(source)}
    device = values[0]['device']
    if (device['gpu_uuid']!=UUIDS[2] or any(x['device']!=device or x['overlay_manifest_sha256']!=expected for x in values)):
        raise ValueError('Probe arms must share GPU2 and each checkpoint must have one exact physical overlay')
    metrics = {k:v for item in values for k,v in item['metrics'].items()}
    seeds = (THIRD,) if early else SEEDS
    if set(metrics)!={f'seed_{seed}/sample_k{k}' for seed in seeds for k in (8,12)}:
        raise ValueError('Incomplete or overlapping GPU2 checkpoint modes')
    return {'metrics':metrics,'device':device,'source':proof,
            'contracts_sha256':{p:a['contract_sha256'] for p,a in zip(profiles,values)}}


def compare(treatment, comparator, seeds, modes=(8,12)):
    out={}
    for k in modes:
        labels=[f'seed_{seed}/sample_k{k}' for seed in seeds]
        out[f'k{k}']={
            'by_seed':{str(seed):paired(treatment[label]['correctness'],comparator[label]['correctness'])
                       for seed,label in zip(seeds,labels)},
            'question_clustered_all_seeds':cluster_seeds([treatment[n]['correctness'] for n in labels],
                                                         [comparator[n]['correctness'] for n in labels])}
    return out


def run(root, early=False):
    names = ('base','full_step030') if early else ('base',*CHECKPOINTS)
    arms={a:read_arm(root,a,early) for a in names}
    base=arms['base']
    if any(v['device']!=base['device'] for v in arms.values()):
        raise ValueError('No cross-engine or cross-GPU timing is permitted')
    seeds=(THIRD,) if early else SEEDS
    effects={f'{a}_vs_base':compare(v['metrics'],base['metrics'],seeds) for a,v in arms.items() if a!='base'}
    if not early:
        for a in ('last4','full'):
            end=start=a
            effects[f'{a}_step030_vs_step015']=compare(arms[end+'_step030']['metrics'],
                                                       arms[start+'_step015']['metrics'],seeds)
    atomic_json(root/('third_seed_audit.json' if early else 'audited_summary.json'),
                {'status':'COMPLETE','scope':'Third seed only' if early else 'All five checkpoints, six cells each',
                 'seeds':list(seeds),'gpu_uuid':base['device']['gpu_uuid'],'test_used':False,
                 'arms':arms,'paired':effects})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--early',action='store_true')
    args=parser.parse_args()
    run(args.out,args.early)
