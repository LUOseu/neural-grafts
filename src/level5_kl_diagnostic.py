#!/usr/bin/env python3
"""Short fixed-prefix BF16 no-op and intervention diagnostics for MATH L5."""

import argparse
from pathlib import Path
import time

import numpy as np

from formal_discovery import atomic_json, digest, read_json
from level5_dev import runtime
from level5_teachers import lora_library, scale_action
from math_output_controls import read_support, reasoning_candidates
from output_control_fit import prefix_metrics


def short_schedule(rows):
    """Choose eight first-draw support trajectories without reading grades."""
    seen = set()
    result = []
    for row in rows:
        if row['member'] != 0 or row['q'] in seen or len(row['token_ids']) < 96:
            continue
        seen.add(row['q'])
        result.append((row['q'], row['token_ids'][:96], [0, 32, 64, 96]))
        if len(result) == 8:
            return result
    raise ValueError('Expected eight short frozen support trajectories')


def compare(base, treated, questions):
    delta = treated.astype(np.float64) - base
    centered = delta - delta.mean(axis=-1, keepdims=True)
    metrics = prefix_metrics(base, centered, centered, questions, temperature=.6)
    return {'kl_nats':metrics['base_to_deep_kl'], 'argmax_flips':metrics['deep_argmax_flips'],
            'changed_logit_fraction':float(np.count_nonzero(delta)/delta.size),
            'max_abs_logit_delta':float(np.abs(delta).max()),
            'centered_logit_rms':float(np.linalg.norm(centered)/np.sqrt(centered.size))}


def run(args):
    support = read_json(args.support_manifest)['support']
    rows, sites = read_support(args.support_dir, args.support_manifest)
    schedule = short_schedule(rows)
    engine = runtime(args, [], support)
    start = time.perf_counter()
    questions = np.array([q for q, _, offsets in schedule for _ in offsets])
    base = engine.matched_prefixes('support', schedule)
    independently_repeated = engine.matched_prefixes('support', schedule)
    separately_hooked = engine.matched_prefixes('support', schedule, steering={
        14: np.zeros(engine.model.config.hidden_size, dtype=np.float32)})
    repeat = compare(base['base_logits'], independently_repeated['base_logits'], questions)
    noop = compare(separately_hooked['base_logits'], separately_hooked['treatment_logits'], questions)
    track = {'status':'RUNNING', 'support_manifest_sha256':digest(args.support_manifest),
             'mode':'Qwen2.5-7B BF16 SDPA, teacher-forced identical sequences, before top-p, T=.6',
             'gpu':engine.torch.cuda.get_device_name(), 'diagnostic_sha256':digest(__file__), 'support_prefixes':[
                {'q': q, 'positions': offsets} for q, _, offsets in schedule],
             'independent_base_recompute': repeat, 'zero_residual_hook_recompute': noop,
             'base_hidden_identical': bool(np.array_equal(base['hidden'], independently_repeated['hidden'])),
             'curves':{}}
    atomic_json(args.out,track)
    print('RECOMPUTE_DONE', repeat, noop, flush=True)
    directions,_ = reasoning_candidates(rows,sites)
    old = lora_library(engine, layers=(14,27), seeds=(260501,),sigma=.001)
    multilayers=tuple(range(14,26)) if args.production_spread else tuple(range(12,20))
    spread=lora_library(engine,layers=multilayers,seeds=(260501,),sigma=.001)
    teachers = {
        'l14_old_negative':old['l14_s260501_negative'],
        'l27_old_positive':old['l27_s260501_positive'],
        'l1_spread_v_proj_positive':{'lowrank':{
            name:delta for layer in multilayers for name,delta in spread[f'l{layer}_s260501_positive']['lowrank'].items()}},
        'l14_residual_positive':{'steering':directions['l14_positive']},
        'l27_residual_positive':{'steering':directions['l27_positive']},
    }
    if args.production_spread:
        selected = teachers['l1_spread_v_proj_positive']
        teachers = {'l1_spread_v_proj_positive': selected,
                    'l1_spread_v_proj_negative': {'lowrank': {
                        name: delta for layer in multilayers for name,delta
                        in spread[f'l{layer}_s260501_negative']['lowrank'].items()}}}
        current = engine.matched_prefixes('support',schedule,**scale_action(selected,0.))
        track['zero_lora_hook_recompute'] = compare(current['base_logits'],current['treatment_logits'],questions)
        current = engine.matched_prefixes('support',schedule,**scale_action(selected,4.))
        repeat = engine.matched_prefixes('support',schedule,**scale_action(selected,4.))
        track['same_lora_recompute'] = compare(current['treatment_logits'],repeat['treatment_logits'],questions)
        atomic_json(args.out,track)
    for name, action in teachers.items():
        curve=[]
        record={'rows':curve}
        track['curves'][name]=record
        scales = (1.,2.,3.,4.,8.) if args.production_spread else (.25,.5,1.,2.,4.,8.,16.)
        for scale in scales:
            pair=engine.matched_prefixes('support',schedule,**scale_action(action,scale))
            if not np.array_equal(pair['base_logits'], base['base_logits']):
                raise ValueError('Base logits drifted during fixed-prefix sweep')
            curve.append({'scale':scale, **compare(pair['base_logits'],pair['treatment_logits'],questions)})
            atomic_json(args.out,track)
            print(name,scale,curve[-1]['kl_nats'],flush=True)
        record['monotone_grid']=all(b['kl_nats']>=a['kl_nats'] for a,b in zip(curve,curve[1:]))
    track.update(status='COMPLETE', diagnostic_wall_s=time.perf_counter()-start)
    atomic_json(args.out,track)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--production-spread',action='store_true')
    for name in ('model','checkout','support-manifest','support-dir','out'):
        parser.add_argument(f'--{name}',required=True,type=Path)
    run(parser.parse_args())
