#!/usr/bin/env python3
"""Zero-preemption MATH Dev64 evaluation of sealed merged GRPO checkpoints."""

import argparse
from pathlib import Path

from turn38_zero_preempt_eval import UUIDS
from turn39_merged_eval import PRIMARY,SECOND,run


def rl_cells(profile,arm):
    if profile=='low':
        return [(PRIMARY,1,True),(PRIMARY,4,False),(SECOND,4,False)]+([(PRIMARY,12,False)] if arm=='base' else [])
    if profile=='k8':
        return [(PRIMARY,8,False),(SECOND,8,False)]+([(PRIMARY,12,False)] if arm=='base' else [])
    if profile=='k12':
        return [(PRIMARY,12,False)]
    raise ValueError('Expected a same-card decode profile')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('model','dev','out'):
        p.add_argument(f'--{name}',type=Path,required=True)
    p.add_argument('--certificate',type=Path)
    p.add_argument('--arm',choices=('base','last2','last4','full'),required=True)
    p.add_argument('--profile',choices=('low','k8','k12'),required=True)
    p.add_argument('--gpu',type=int,choices=UUIDS,required=True)
    opts=p.parse_args()
    opts.exit=None
    opts.do_fixed_work=False
    run(opts,plan_fn=rl_cells)
