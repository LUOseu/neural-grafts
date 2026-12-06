#!/usr/bin/env python3
"""Publish the six-cell Full/Base contrast ahead of the longer midpoint panel."""

import argparse
from pathlib import Path
from time import sleep

from blackbox_factorial import paired
from formal_discovery import atomic_json, read_json
from turn39_math_audit import cluster_seeds
from turn43_math_eval import SEEDS
from turn43_probe_audit import compare, read_arm


def build(out):
    base = read_arm(out,'base')
    full = read_arm(out,'full_step030')
    if full['device']!=base['device']:
        raise ValueError('The pooled GPU2 evaluation must use one engine/device contract')
    left,right = full['metrics'],base['metrics']
    cross=[(left[f'seed_{s}/sample_k8'],right[f'seed_{s}/sample_k12']) for s in SEEDS]
    return {'status':'COMPLETE','gpu_uuid':base['device']['gpu_uuid'],'seeds':list(SEEDS),'test_used':False,
            'arms':{'base':base,'full_step030':full},'same_k':compare(left,right,SEEDS),
            'full_k8_vs_base_k12':{
                'question_clustered_all_seeds':cluster_seeds([a['correctness'] for a,_ in cross],
                                                              [b['correctness'] for _,b in cross]),
                'by_seed':{str(s):paired(a['correctness'],b['correctness']) | {
                    'same_card_inference_wall_saving':1-a['wall_s']/b['wall_s']}
                    for s,(a,b) in zip(SEEDS,cross)}}}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    while not all((args.out/'eval'/arm/'first_two'/'summary.json').is_file() for arm in ('base','full_step030')):
        path=args.out/'status.json'
        if path.is_file() and read_json(path)['status']=='FAILED':
            raise SystemExit('GPU2 probe failed before completing the pooled Full/Base panel')
        sleep(25)
    atomic_json(args.out/'pooled_full_vs_base_audit.json',build(args.out))
