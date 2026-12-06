#!/usr/bin/env python3
"""Recompute Lever 1 resident single-card cost from its frozen rollout receipt summaries."""

import argparse
import math
from pathlib import Path

from formal_discovery import atomic_json, digest, read_json


def account(root):
    root=Path(root)
    outcome=read_json(root/'summary.json')
    if outcome['status']!='COMPLETE' or outcome['contract_sha256']!=digest(root/'contract.json'):
        raise ValueError('Expected a completed Lever 1 run with its original device contract')
    device=read_json(root/'contract.json')['device_uuid']
    keys=('shared','base','entropy','random')
    records={}
    source_hashes={}
    for stage in keys:
        folder=root/'dev64'/stage
        path=folder/'summary.json'
        record=read_json(path)
        contract_path=folder/'contract.json'
        if (record['status']!='COMPLETE' or record['contract_sha256']!=digest(contract_path)
                or read_json(contract_path)['runtime_provenance']['device_uuid']!=device):
            raise ValueError(f'Invalid receipt chain or unexpected device: {stage}')
        numbers=[record[name] for name in ('generation_wall_s','grading_wall_s')]
        if not all(math.isfinite(value) and value>=0 for value in numbers):
            raise ValueError(f'Invalid stage timers: {stage}')
        records[stage]=record
        source_hashes[stage]=digest(path)
    for comparison,other in (('baseline_vs_entropy','base'),('random_vs_entropy','random')):
        expected={'shared':source_hashes['shared'],'base':source_hashes[other], 'treated':source_hashes['entropy']}
        if outcome[comparison]['source_summary_sha256']!=expected:
            raise ValueError(f'Final quality comparison disagrees with the timing receipts: {comparison}')
    costs={}
    shared=records['shared']
    for arm in keys[1:]:
        suffix=records[arm]
        generation=shared['generation_wall_s']+suffix['generation_wall_s']
        grading=shared['grading_wall_s']+suffix['grading_wall_s']
        costs[arm]={'generation_wall_s':generation,'grading_wall_s':grading,
                    'generation_only_gpu_h':generation/3600.,
                    'generation_plus_grading_gpu_resident_h':(generation+grading)/3600.,
                    'generated_tokens':shared['generated_tokens']+suffix['generated_tokens']}
    return {'status':'COMPLETE','physical_gpu_uuid':device,'arm_cost':costs,
            'resident_h_definition':'Measured stage generation and grading wall seconds charged to one held card. '
                'Model loading, support calibration, no-op verification, and receipt IO are outside this sum.',
            'shared_stage_charged_once_per_policy':True,'quality_summary_sha256':digest(root/'summary.json'),
            'stage_summary_sha256':source_hashes}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    atomic_json(args.out,account(args.run))


if __name__=='__main__':
    main()
