#!/usr/bin/env python3
"""Frozen Turn43 MATH L5 native Dev64 sampling cells."""

import argparse
from pathlib import Path

from turn38_zero_preempt_eval import UUIDS
from turn39_merged_eval import PRIMARY, SECOND, run


THIRD = 430733
SEEDS = (PRIMARY,SECOND,THIRD)
ARMS = ('base','last4_step015','full_step015','last4_step030','full_step030','last8','last14')
NEW_PROFILE = 'turn43_new'
PROFILES = {'turn43':SEEDS,'third':(THIRD,),'first_two':(PRIMARY,SECOND),NEW_PROFILE:SEEDS}


def cells(profile, arm):
    if arm not in ARMS or profile not in PROFILES:
        raise ValueError('Expected a declared Turn43 dev-only sampling arm')
    sampling = [(seed,k,False) for seed in PROFILES[profile] for k in (8,12)]
    if profile==NEW_PROFILE:
        if arm not in ('base','last8','last14'):
            raise ValueError('Only the fresh Last8/Last14 pairs use the expanded grid')
        return [(PRIMARY,1,True),(PRIMARY,4,False),(SECOND,4,False)] + sampling
    return sampling


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('model','dev','out'):
        parser.add_argument(f'--{key}',type=Path,required=True)
    parser.add_argument('--certificate',type=Path)
    parser.add_argument('--arm',choices=ARMS,required=True)
    parser.add_argument('--profile',choices=PROFILES,default='turn43')
    parser.add_argument('--gpu',type=int,choices=UUIDS,required=True)
    args = parser.parse_args()
    args.exit = None
    run(args,plan_fn=cells)
