#!/usr/bin/env python3
"""Sealed BF16 merge of plain rank16 LoRA on all seven Qwen projections."""

import argparse
import math
from pathlib import Path
import re

from formal_discovery import read_json
from turn39_checkpoint_merge import native_checkpoint_overlay,staged_overlay as _stage

PROJECTIONS={'self_attn':('q_proj','k_proj','v_proj','o_proj'),
             'mlp':('gate_proj','up_proj','down_proj')}
TARGETS={name for names in PROJECTIONS.values() for name in names}
TAIL_DEPTHS={'last2':2,'last4':4,'last8':8,'last14':14}
KEY=re.compile(r'^(?:base_model\.model\.)?(model\.layers\.(\d+)\.(self_attn|mlp)\.(\w+))'
               r'\.lora_([AB])(?:\.default)?\.weight$')


def parse_key(name):
    m=KEY.fullmatch(name)
    if not m:
        raise ValueError(f'Invalid native plain LoRA key: {name}')
    module,layer,part,projection,role=m.groups()
    if projection not in PROJECTIONS[part]:
        raise ValueError(f'Unexpected projection in {name}')
    return module+'.weight',role,int(layer),projection


def verify_targets(records,total_layers,depth):
    first=0 if depth=='full' else total_layers-TAIL_DEPTHS[depth]
    allowed=list(range(first,total_layers))
    if { (layer,name) for _,_,layer,name in records }!={(layer,name) for layer in allowed for name in TARGETS}:
        raise ValueError('Adapter does not address exactly all seven projections in the declared blocks')
    return allowed


def adapter_plan(adapter,base,layers,depth,scale,*,explicit_layers=None):
    from safetensors import safe_open

    cfg=adapter/'adapter_config.json'
    c=read_json(cfg)
    if (c['peft_type']!='LORA' or int(c['r'])!=16 or set(c['target_modules'])!=TARGETS
            or c['bias']!='none' or Path(c['base_model_name_or_path']).resolve()!=base
            or any(c.get(x) for x in ('fan_in_fan_out','use_dora','use_rslora','lora_bias','rank_pattern',
                                      'alpha_pattern','modules_to_save','layer_replication','trainable_token_indices'))):
        raise ValueError('Expected exact rank16 seven-projection LoRA on the frozen Qwen base')
    alpha=float(c['lora_alpha'])
    if not math.isfinite(alpha) or alpha<=0 or scale!=1.:
        raise ValueError('GRPO evaluation uses the single current adapter strength')
    weights=adapter/'adapter_model.safetensors'
    with safe_open(weights,framework='pt',device='cpu') as f:
        named=[(name,parse_key(name)) for name in f.keys()]
    if explicit_layers is None:
        used=verify_targets([r for _,r in named],layers,depth)
    else:
        used=list(explicit_layers)
        if (any(not 0<=i<layers for i in used) or
                {(rec[2],rec[3]) for _,rec in named}!={(i,p) for i in used for p in TARGETS}):
            raise ValueError('Adapter has projections outside its declared sparse mask')
    if c.get('layers_to_transform') is not None and sorted(c['layers_to_transform'])!=used:
        raise ValueError('The PEFT declared layers differ from its actual factor keys')
    parts={}
    for key,(native,role,_,_) in named:
        factors=parts.setdefault(native,{})
        if role in factors:
            raise ValueError(f'Duplicate projection factor: {native}/{role}')
        factors[role]=key
    for factors in parts.values():
        if set(factors)!={'A','B'}:
            raise ValueError('Missing matched plain LoRA factors')
        factors.update(rank=16,alpha=alpha,coefficient=alpha/16)
    return cfg,weights,used,parts


def staged_overlay(base,adapter,out,depth):
    return _stage(base,adapter,out,depth,plan_builder=adapter_plan)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('base','adapter','out'):
        p.add_argument(f'--{name}',required=True,type=Path)
    p.add_argument('--depth',required=True,choices=(*TAIL_DEPTHS,'full'))
    a=p.parse_args()
    r=staged_overlay(a.base,a.adapter,a.out,a.depth)
    print('sealed',len(r['targets']),'projections',r['derived_bytes'],'bytes')
