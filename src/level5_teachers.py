#!/usr/bin/env python3
"""Freeze and compare compact, forward-only interventions for MATH Level 5."""

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import numpy as np

from formal_discovery import digest
from intervention_runtime import OutputIntervention, ProjectionDelta
from output_control_fit import prefix_metrics, random_bias


LORA_LAYERS = (14, 27)
LORA_BLOCK_LAYERS = tuple(range(14, 26))
LORA_SEEDS = (260501, 260502)
PSV_SEEDS = tuple(range(260551, 260559))
PSV_SIGMA = .5
STRENGTH_GRID = (.25, .5, 1., 2., 4.)


def _projection_seed(seed, name):
    material = f'level5-lora-v1:{seed}:{name}'.encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:8], 'big')


def lora_library(runtime, *, layers=LORA_LAYERS, seeds=LORA_SEEDS, sigma=.001, rank=8):
    """One V-projection per teacher, plus signed controls using the exact same Gaussian factors."""
    layers, seeds = tuple(layers), tuple(seeds)
    if (not np.isfinite(sigma) or sigma <= 0 or type(rank) is not int or rank < 1
            or not layers or not seeds or len(set(layers)) != len(layers) or len(set(seeds)) != len(seeds)
            or any(type(x) is not int or x < 0 for x in (*layers, *seeds))):
        raise ValueError('Expected distinct nonnegative layers and seeds, positive RMS and rank')
    output = {}
    for layer in layers:
        name = f'model.layers.{layer}.self_attn.v_proj'
        module = runtime.model.get_submodule(name)
        d, v = module.in_features, module.out_features
        if rank > min(d, v):
            raise ValueError(f'Rank {rank} exceeds the shape of {name}')
        for seed in seeds:
            rng = np.random.default_rng(_projection_seed(seed, name))
            down = rng.standard_normal((rank, d), dtype=np.float32)
            up = rng.standard_normal((v, rank), dtype=np.float32)
            # ||U D||_F^2 = tr((U^T U)(D D^T)); no dense update is created.
            up64, down64 = up.astype(np.float64), down.astype(np.float64)
            up_gram = np.einsum('ir,is->rs', up64, up64)
            down_gram = np.einsum('ri,si->rs', down64, down64)
            rms = np.sqrt(np.sum(up_gram*down_gram)/(v*d))
            if not np.isfinite(rms) or rms <= 0:
                raise ArithmeticError('Generated low-rank factors have invalid RMS')
            magnitude = float(sigma/rms)
            for suffix, sign in (('positive', 1.), ('negative', -1.)):
                key = f'l{layer}_s{seed}_{suffix}'
                output[key] = {'lowrank': {name: ProjectionDelta(down, up, sign*magnitude)}}
    return output


def multilayer_lora_library(runtime, *, layers=LORA_BLOCK_LAYERS, seeds=(260501,), sigma=.001, rank=8):
    """Join signed rank-r V-projections as one unmerged block intervention per seed."""
    layers, seeds = tuple(layers), tuple(seeds)
    components = lora_library(runtime, layers=layers, seeds=seeds, sigma=sigma, rank=rank)
    result = {}
    for seed in seeds:
        for sign in ('positive', 'negative'):
            block = {}
            for layer in layers:
                block.update(components[f'l{layer}_s{seed}_{sign}']['lowrank'])
            result[f'l{min(layers)}-{max(layers)}_s{seed}_{sign}'] = {'lowrank': block}
    return result



def scale_action(action, factor):
    """Scale an intervention without updating model parameters or random factors."""
    if not np.isfinite(factor) or factor < 0:
        raise ValueError('The signed direction is fixed; its strength must be finite and nonnegative')
    if set(action) == {'steering'}:
        return {'steering': {layer: np.asarray(value)*factor for layer,value in action['steering'].items()}}
    if set(action) == {'lowrank'}:
        return {'lowrank': {name:replace(delta, scale=delta.scale*factor)
                            for name,delta in action['lowrank'].items()}}
    if set(action) == {'output_control'}:
        control = action['output_control']
        return {'output_control': replace(control, scale=control.scale*factor)}
    if not action:
        return {}
    raise ValueError('Expected a single frozen intervention kind')


def measured_teacher_kl(runtime, panel, prefixes, action, *, temperature=.6, chunk=4):
    """Compute equal-question full-vocabulary KL(base||deep) with bounded CPU chunks."""
    if not prefixes or chunk < 1:
        raise ValueError('Require a nonempty frozen prefix schedule and positive chunk')
    totals = {}
    positions = 0
    started = time.perf_counter()
    for first in range(0,len(prefixes),chunk):
        subset = prefixes[first:first+chunk]
        result = runtime.matched_prefixes(panel,subset,**action)
        expected = [(q,p) for q,_,offsets in subset for p in offsets]
        if list(zip(result['qids'],result['positions'])) != expected:
            raise ValueError('Matched prefix results changed question or position order')
        for q in set(result['qids']):
            mask = result['qids'] == q
            base, delta = result['base_logits'][mask],result['centered_delta'][mask]
            metrics = prefix_metrics(base,delta,delta,temperature=temperature)
            acc, count, flipped = totals.get(int(q),(0.,0,0))
            totals[int(q)] = (acc+metrics['base_to_deep_kl']*len(base), count+len(base),
                              flipped+metrics['deep_argmax_flips'])
        positions += len(expected)
    return {'base_to_deep_kl':float(np.mean([total/n for total,n,_ in totals.values()])),
            'argmax_flips':sum(flips for _,_,flips in totals.values()), 'positions':positions,
            'questions':len(totals),'temperature':temperature,'measurement_wall_s':time.perf_counter()-started}


def teacher_acceptance(measurement, *, target_kl=.02, noise_floor=None,
                       relative_tolerance=.25, minimum_snr=50.):
    """Gate measured KL, never a nominal scale or fitted prediction."""
    values = (measurement, target_kl, relative_tolerance, minimum_snr)
    if (not np.isfinite(values).all() or measurement < 0 or target_kl <= 0
            or not 0 <= relative_tolerance <= .5 or minimum_snr <= 0
            or (noise_floor is not None and (not np.isfinite(noise_floor) or noise_floor < 0))):
        raise ValueError('Expected valid measured KL, target band and observed noise floor')
    lower = target_kl * (1 - relative_tolerance)
    upper = target_kl * (1 + relative_tolerance)
    matched = bool(lower <= measurement <= upper)
    noise_pass = None if noise_floor is None else bool(measurement > minimum_snr * noise_floor)
    return {'matched': matched, 'eligible': matched and noise_pass is not False,
            'target_kl_band': [lower, upper], 'noise_floor': noise_floor,
            'noise_floor_verified': noise_floor is not None,
            'minimum_snr': minimum_snr,
            'snr': measurement / noise_floor if noise_floor else None,
            'noise_pass': noise_pass}


def calibrate_teacher(runtime, panel, prefixes, action, *, target_kl, temperature=.6,
                      scales=STRENGTH_GRID, chunk=4, relative_tolerance=.25,
                      noise_floor=None, expand=False, max_scale=64., refinement_steps=6):
    """Test actual teacher KL at each point; expand geometrically and refine observed crossings."""
    scales = tuple(map(float, scales))
    if (not scales or not np.isfinite(scales).all() or min(scales) <= 0
            or len(set(scales)) != len(scales) or not np.isfinite(max_scale)
            or max_scale < max(scales) or type(refinement_steps) is not int or refinement_steps < 0):
        raise ValueError('Expected a positive distinct strength grid and valid refinement limits')
    teacher_acceptance(0., target_kl=target_kl, noise_floor=noise_floor,
                       relative_tolerance=relative_tolerance)

    def evaluate(scale):
        measured = measured_teacher_kl(runtime,panel,prefixes,scale_action(action,scale),
                                       temperature=temperature,chunk=chunk)
        acceptance = teacher_acceptance(measured['base_to_deep_kl'],target_kl=target_kl,
                                        noise_floor=noise_floor,relative_tolerance=relative_tolerance)
        return measured | acceptance | {'scale':scale}

    scale_grid = sorted(scales)
    grid = {}
    if expand:
        smallest, largest = scale_grid[0], scale_grid[-1]
        while largest < max_scale:
            largest = min(max_scale,2*largest)
            scale_grid.append(largest)
        # If even the smallest initial point is too strong, allow finite downward probes.
        scale_grid = [smallest/8,smallest/4,smallest/2,*scale_grid]
        pivot = min(scale_grid,key=lambda strength:abs(np.log2(strength)))
        grid[pivot] = evaluate(pivot)
        low_side = sorted((s for s in scale_grid if s < pivot),reverse=True)
        high_side = [s for s in scale_grid if s > pivot]
        initial_below = grid[pivot]['base_to_deep_kl'] < target_kl
        strength_order = high_side+low_side if initial_below else low_side+high_side
    else:
        strength_order = scale_grid

    for scale in strength_order:
        if expand and any(trial['eligible'] for trial in grid.values()):
            break
        trial = grid[scale] = evaluate(scale)
        crossed = expand and (trial['base_to_deep_kl'] < target_kl) != initial_below
        if crossed:
            break

    if expand:
        for _ in range(refinement_steps):
            if any(trial['eligible'] for trial in grid.values()):
                break
            observed = sorted(grid)
            crossings = [(lo,hi) for lo,hi in zip(observed,observed[1:])
                         if (grid[lo]['base_to_deep_kl'] < target_kl) !=
                            (grid[hi]['base_to_deep_kl'] < target_kl)]
            if not crossings:
                break
            lo,hi = min(crossings,key=lambda edge: np.log(edge[1]/edge[0]))
            strength = float(np.sqrt(lo*hi))
            if strength in grid or lo >= strength or strength >= hi:
                break
            grid[strength] = evaluate(strength)

    results = list(grid.values())
    result = min(results,key=lambda trial:(not trial['eligible'],
                 abs(trial['base_to_deep_kl']-target_kl),trial['scale']))
    ordered = sorted(results,key=lambda trial:trial['scale'])
    reversals = sum(a['base_to_deep_kl'] > b['base_to_deep_kl'] for a,b in zip(ordered,ordered[1:]))
    return scale_action(action,result['scale']), result | {
        'target_kl':float(target_kl), 'absolute_error':float(abs(result['base_to_deep_kl']-target_kl)),
        'relative_tolerance':relative_tolerance, 'scale_grid':results,'fit_panel':panel,
        'non_monotone_steps':reversals, 'max_scale':max_scale,
        'choice':'prefer observed eligible KL, then absolute KL error, then lower strength'}



def fixed_logit_members(vocab, seeds=PSV_SEEDS, *, sigma=PSV_SIGMA):
    """Fixed across all tokens and questions. Centering removes only the softmax gauge."""
    seeds = tuple(seeds)
    if not seeds or len(set(seeds))!=len(seeds) or not np.isfinite(sigma) or sigma <= 0:
        raise ValueError('Expected distinct seeds and positive fixed logit bias scale')
    return {f'psv_{seed}': {'output_control':OutputIntervention(
        np.asarray(sigma*random_bias(vocab,seed),dtype=np.float32))}
            for seed in seeds}


def select_psv(runtime, library, question_ids, *, k=4, max_tokens=512, ingress=16, stream=685):
    """Small-budget faithful-style PSV screening: greedy, support-only, stable tie order."""
    question_ids = tuple(question_ids)
    if (not 1<=k<=len(library) or not question_ids or len(set(question_ids))!=len(question_ids)
            or min(ingress,max_tokens)<1):
        raise ValueError('Invalid frozen greedy PSV support schedule')
    scores = []
    for name,action in library.items():
        success = tokens = 0
        start = time.perf_counter()
        for first in range(0,len(question_ids),ingress):
            expected = [(0,q) for q in question_ids[first:first+ingress]]
            rows,_ = runtime.generate('support',expected,temperature=0.,stream=stream,
                                      max_tokens=max_tokens,feature_keys=[],**action)
            if [(row['member'],row['q']) for row in rows] != expected:
                raise ValueError('PSV support screening changed ticket ordering')
            success += sum(bool(row['correct']) for row in rows)
            tokens += sum(row['tokens'] for row in rows)
        scores.append({'member':name,'correct':success,'accuracy_pct':100*success/len(question_ids),
                       'generated_tokens':tokens,'generation_wall_s':time.perf_counter()-start})
    ordered = sorted(scores,key=lambda row:(-row['correct'],row['member']))
    selected = [row['member'] for row in ordered[:k]]
    return [library[name] for name in selected], {
        'screen_panel':'support','question_ids':list(question_ids),'candidates':len(library),'top_k':k,
        'max_tokens':max_tokens,'temperature':0.,'stream':stream,
        'selected_members':selected,'scores':ordered,
        'generated_tokens':sum(row['generated_tokens'] for row in ordered),
        'generation_wall_s':sum(row['generation_wall_s'] for row in ordered)}


def save_teacher(path, action, *, provenance=None):
    """Atomically archive only numeric factors and a manifest, with no pickle payload."""
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    arrays = {}
    items = []
    if set(action) == {'steering'}:
        for layer, direction in sorted(action['steering'].items()):
            key = f'direction_{layer}'
            arrays[key] = direction
            items.append({'layer':layer,'factor':key})
        kind = 'steering'
    elif set(action) == {'lowrank'}:
        for i,(name,delta) in enumerate(sorted(action['lowrank'].items())):
            down, up = f'down_{i}', f'up_{i}'
            arrays[down],arrays[up] = delta.down,delta.up
            items.append({'projection':name,'down':down,'up':up,'scale':delta.scale})
        kind = 'lowrank'
    else:
        raise ValueError('Archive exactly one deep teacher')
    if (not items or np.any([not np.isfinite(values).all() for values in arrays.values()])):
        raise ValueError('Teacher factors must be nonempty and finite')
    metadata = {'version':'level5_deep_teacher_v1','kind':kind,'items':items,'provenance':provenance or {}}
    with NamedTemporaryFile(dir=path.parent,delete=False) as handle:
        tmp = Path(handle.name)
        try:
            np.savez(handle,manifest=json.dumps(metadata,allow_nan=False,sort_keys=True),**arrays)
            handle.flush()
            os.replace(tmp,path)
        finally:
            tmp.unlink(missing_ok=True)
    return digest(path)


def load_teacher(path):
    with np.load(path,allow_pickle=False) as archive:
        metadata = json.loads(archive['manifest'].item())
        if metadata['version']!='level5_deep_teacher_v1':
            raise ValueError('Unknown teacher archive')
        if metadata['kind']=='steering':
            return {'steering':{item['layer']:archive[item['factor']] for item in metadata['items']}},metadata
        if metadata['kind']=='lowrank':
            return {'lowrank':{item['projection']:ProjectionDelta(archive[item['down']],archive[item['up']],item['scale'])
                               for item in metadata['items']}},metadata
        raise ValueError('Unknown deep teacher kind')
