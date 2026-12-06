#!/usr/bin/env python3
"""Bounded production-model smoke for the unified HF intervention path."""

import argparse
from pathlib import Path

import numpy as np

from formal_discovery import atomic_json, digest, read_json
from intervention_runtime import InterventionRuntime, OutputIntervention, ProjectionDelta
from math_output_controls import paired_ladder_generation
from math_pilot import validate_manifest


def run(args):
    questions=validate_manifest(read_json(args.manifest),'support')[:2]
    config={'official_checkout':str(args.checkout),'model':str(args.model),'task':'math_pilot',
            'seed':83141,'max_tokens':8}
    runtime=InterventionRuntime(config,{'support':questions,'dev':[],'test':[]},layers=(14,27),
                                messages=lambda row:row['messages'],score=lambda *_:('',False,0.))
    requests=[(1,0),(1,1)]
    baseline,_=runtime.generate('support',requests,temperature=.6,stream=93,feature_keys=[])
    schedule=[(row['q'],row['token_ids'],[0,min(2,row['tokens'])]) for row in baseline]
    seed=np.random.default_rng(4121)
    d=runtime.feature_dimension
    v=runtime.model.config.vocab_size
    factor_a=(seed.normal(size=(d,8))/np.sqrt(d)).astype(np.float32)
    factor_b=(seed.normal(size=(8,v))*.05).astype(np.float32)
    bias=(seed.normal(size=v)*.02).astype(np.float32)
    name='model.layers.14.self_attn.v_proj'
    target=runtime.model.get_submodule(name)
    original=target.weight.detach().clone()
    controls={'base':{},'residual':{'steering':{14:(seed.normal(size=d)*.03).astype(np.float32)}},
              'rank0':{'output_control':OutputIntervention(bias)},
              'rank8':{'output_control':OutputIntervention(bias,factor_a,factor_b,np.zeros(d,dtype=np.float32))},
              'unmerged_lora':{'lowrank':{name:ProjectionDelta(
                  (seed.normal(size=(8,target.in_features))/np.sqrt(target.in_features)).astype(np.float32),
                  (seed.normal(size=(target.out_features,8))*.01).astype(np.float32))}}}
    observed={}
    for label,action in controls.items():
        receipt=runtime.matched_prefixes('support',schedule,**action)
        centered=receipt['centered_delta']
        if not np.isfinite(centered).all() or (label!='base' and np.abs(centered).max()<=1e-5):
            raise ValueError(f'BF16 smoke did not capture the intervention for {label}')
        observed[label]={'positions':len(centered),'max_abs_centered_delta':float(np.abs(centered).max())}
    paired=paired_ladder_generation(runtime,'support',[0,1],controls,cap=8,budget=10,slots=2)
    if not runtime.torch.equal(original,target.weight) or any(module._forward_hooks for module in runtime.model.modules()):
        raise ValueError('Forward intervention changed the model after teardown')
    for label,row in paired['continuations'].items():
        if max(row['tokens_by_question'].values())>10:
            raise ValueError('Same-path free generation exceeded the smoke token allowance')
        observed[label]['free_tokens']=row['tokens_by_question']
    restored,_=runtime.generate('support',requests,temperature=.6,stream=93,feature_keys=[])
    atomic_json(args.out,{'status':'COMPLETE','scope':'two support prompts, bounded hardware smoke, no quality scores',
                         'engine_dtype':str(runtime.model.dtype),'device':runtime.torch.cuda.get_device_name(),
                         'base_tickets_restore_identical':[a['token_ids']==b['token_ids'] for a,b in zip(baseline,restored)],
                         'arms':observed,'support_manifest_sha256':digest(args.manifest)})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('model','checkout','manifest','out'):
        parser.add_argument(f'--{name}',required=True,type=Path)
    run(parser.parse_args())


if __name__=='__main__':
    main()
