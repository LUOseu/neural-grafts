#!/usr/bin/env python3
"""MATH L5 Dev64 with paired seed, device, and zero-preemption contracts."""

import argparse
from pathlib import Path

from turn38_zero_preempt_eval import UUIDS
from turn39_merged_eval import PRIMARY, SECOND, run
from turn41_merge import EVAL_ARMS


ARMS=('base','last2',*EVAL_ARMS['math'])


def cells(profile, arm):
    if profile!='turn42' or arm not in ARMS:
        raise ValueError('Require a declared Turn42 primary MATH arm')
    return [(PRIMARY,1,True),(PRIMARY,4,False),(SECOND,4,False),
            (PRIMARY,8,False),(SECOND,8,False),(PRIMARY,12,False)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model','dev','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--certificate',type=Path)
    parser.add_argument('--arm',choices=ARMS,required=True)
    parser.add_argument('--gpu',type=int,choices=UUIDS,required=True)
    args = parser.parse_args()
    args.exit = None
    args.profile = 'turn42'
    run(args,plan_fn=cells)
