#!/usr/bin/env python3
"""Summarize the frozen depth-study fits with the shared Turn 42 receipt auditor."""

import argparse
from pathlib import Path

from formal_discovery import atomic_json, read_json
from turn40_checkpoint_merge import TAIL_DEPTHS
from turn40_data import load_panel
from turn42_training_audit import TASKS, summarize


ARM_RATES={'countdown':{'last8':.0002},'math':{'last8':.0002,'last14':.00015}}


def build(root,inputs):
    tasks={}
    for task,recipes in ARM_RATES.items():
        spec=TASKS[task]
        support=load_panel(inputs/spec['manifest'],spec['sha'],task)
        tasks[task]={}
        for arm,lr in recipes.items():
            fit=root/task/'fit'/arm
            c=fit/'contract.json'
            n=TAIL_DEPTHS[arm]
            if c.is_file():
                config=read_json(c)
                if config['layers']!=list(range(28-n,28)) or config['gradient_spectrum_only']:
                    raise ValueError(f'Unexpected trainable block or diagnostic in formal fit: {fit}')
            tasks[task][arm]=summarize(fit,task,arm,support,lr=lr)
    return {'scope':'Frozen support only. Epoch reward comparisons use the same question identities with fresh rollouts.',
            'locked_split_used':False,'tasks':tasks}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--inputs',type=Path,required=True)
    a=p.parse_args()
    atomic_json(a.root/'training_audit.json',build(a.root,a.inputs))
