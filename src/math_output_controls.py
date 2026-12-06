#!/usr/bin/env python3
"""Support-only reasoning directions and matched MATH continuation batches."""

import argparse
from collections import defaultdict, deque
from pathlib import Path
import tempfile
import time

import numpy as np

from contrastive_steering import fit_basis
from formal_discovery import atomic_json, digest, read_json
from math_pilot import RESOLVED, validate_manifest

LAYERS = (14, 27)
SEED = 60931
ABS_CAP = 2048
POOL_CAP = 4096


def reasoning_candidates(rows, sites, *, scale=.03, seed=SEED):
    windows = [row['outcomes']['2048'] for row in rows]
    mask = np.asarray([window['normalized_kind'] in RESOLVED and window['gold_kind'] in RESOLVED
                       for window in windows], dtype=bool)
    for values in sites.values():
        mask &= np.isfinite(values).all(axis=1)
    labels = np.asarray([w['normalized_correct'] for w in windows], dtype=bool)
    questions = np.asarray([r['q'] for r in rows])
    bases = fit_basis({layer: values[mask] for layer, values in sites.items()},
                      labels[mask], questions[mask], max_rank=1)
    rng = np.random.default_rng(seed)
    candidates = {'zero': {}}
    for layer, basis in bases.items():
        size = scale*basis.hidden_norm
        positive = np.asarray(size*basis.vectors[0], dtype=np.float32)
        random = rng.standard_normal(positive.size)
        random = np.asarray(random*(size/np.linalg.norm(random)), dtype=np.float32)
        candidates.update({f'l{layer}_positive': {layer: positive}, f'l{layer}_negative': {layer: -positive},
                           f'l{layer}_random': {layer: random}})
    return candidates, {'site': 'reasoning_mean', 'eligible_trajectories': int(mask.sum()),
                        'total_trajectories': len(rows), 'scale': scale, 'seed': seed,
                        'layers': {str(layer): basis.to_json() for layer, basis in bases.items()}}


def read_support(folder, manifest_path):
    questions = validate_manifest(read_json(manifest_path), 'support')
    contract = read_json(folder/'contract.json')
    completion = read_json(folder/'summary.json')
    if (contract['panel'] != 'support' or contract['questions'] != len(questions) or contract['draws'] != 8
            or contract['split_sha256'] != digest(manifest_path)
            or completion['status'] != 'COMPLETE'
            or completion['contract_sha256'] != digest(folder/'contract.json')):
        raise ValueError('Expected the complete frozen support-only capture')
    rows, sites = [], {layer: [] for layer in LAYERS}
    for batch, checksums in sorted(completion['covered_file_hashes'].items()):
        ballots, features = folder/'ballots'/f'{batch}.json', folder/'features'/f'{batch}.npz'
        if digest(ballots) != checksums['ballots_sha256'] or digest(features) != checksums['features_sha256']:
            raise ValueError(f'Support artifact checksum mismatch for {batch}')
        shard = read_json(ballots)['rows']
        rows.extend(shard)
        with np.load(features, allow_pickle=False) as data:
            for layer in LAYERS:
                values = data[f'l{layer}_reasoning_mean']
                if values.ndim != 2 or len(values) != len(shard):
                    raise ValueError(f'Hidden states are out of alignment at {batch}')
                sites[layer].append(values)
    expected = [(draw,q) for draw in range(8) for q in range(len(questions))]
    if [(row['member'],row['q']) for row in rows] != expected:
        raise ValueError('Support capture omitted or reordered question/draw pairs')
    return rows, {layer: np.concatenate(values) for layer, values in sites.items()}


def select_prefixes(rows, max_positions, *, seed=SEED):
    """Fixed teacher-forced prefixes sampled without reading answer correctness."""
    rng = np.random.default_rng(seed)
    eligible = defaultdict(list)
    per_trace = {}
    for row in rows:
        gold_free = row['outcomes']['2048']['pre_boxed_step']
        n = len(row['token_ids'])
        limit = min(n, gold_free) if gold_free is not None else n
        if limit < 1:
            continue
        key = (int(row['q']), int(row['member']))
        per_trace[key] = row['token_ids']
        # Round-robin across questions before selecting another position from any question.
        eligible[key[0]].extend((key, p) for p in range(1, limit+1))
    queues = {q: deque(values[i] for i in rng.permutation(len(values))) for q, values in eligible.items()}
    active = deque(sorted(queues))
    selected = defaultdict(list)
    for _ in range(max_positions):
        if not active:
            break
        q = active.popleft()
        key, p = queues[q].popleft()
        selected[key].append(p)
        if queues[q]:
            active.append(q)
    if not selected:
        raise ValueError('No eligible teacher-forced positions')
    return [(key[0], per_trace[key], sorted(pos)) for key, pos in sorted(selected.items())]


def generate_second_batch(runtime, panel, qids, action, *, budget=POOL_CAP, cap=ABS_CAP,
                          slots=4, ingress=16, temperature=.6, stream=661):
    """Freeze slot order, bank cap and abstention while keeping matched RNG ticket IDs."""
    if min(budget,cap,slots,ingress)<1 or not qids or len(qids)!=len(set(qids)):
        raise ValueError('Invalid paired continuation schedule')
    spend = dict.fromkeys(qids, 0)
    answers = {q: [] for q in qids}
    occupied = 0.0
    for slot in range(slots):
        requests = [(slot,q) for q in qids if spend[q] < budget]
        for i in range(0,len(requests),ingress):
            wanted = requests[i:i+ingress]
            allowances = [min(cap,budget-spend[q]) for _,q in wanted]
            start = time.perf_counter()
            rows, _ = runtime.generate(panel, wanted, temperature=temperature, stream=stream,
                                       max_tokens=cap, ticket_caps=allowances, feature_keys=[], **action)
            occupied += time.perf_counter()-start
            if [(r['member'],r['q']) for r in rows] != wanted:
                raise ValueError('Paired generation changed ticket identity or order')
            for row, maximum in zip(rows, allowances):
                q,tokens = row['q'],row['tokens']
                if not 1 <= tokens <= maximum:
                    raise ValueError('Generation exceeded reserved token allowance')
                spend[q] += tokens
                truncated = maximum < cap and tokens == maximum and row['finish_reason'] == 'length'
                answers[q].append(row | {'budget_abstention': truncated} |
                                  ({'answer':'', 'correct':False} if truncated else {}))
    return {'questions': answers, 'generated_tokens': sum(spend.values()), 'tokens_by_question': spend,
            'offers': sum(map(len, answers.values())), 'generation_wall_s': occupied,
            'max_tokens_per_question': budget}


def capture_prefix_matrices(runtime, panel, assignments, action, scratch, *, chunk=4, storage_name=None):
    """Store bounded chunks and verify paired rows before exposing them to the solver."""
    if not assignments or chunk < 1:
        raise ValueError('A nonempty frozen prefix schedule and positive chunk size are required')
    storage_name = storage_name or panel
    n=sum(len(positions) for _,_,positions in assignments)
    cursor, arrays = 0, {}
    for start in range(0,len(assignments),chunk):
        subset=assignments[start:start+chunk]
        batch=runtime.matched_prefixes(panel,subset,**action)
        expected=[(q,p) for q,_,positions in subset for p in positions]
        if list(zip(batch['qids'],batch['positions']))!=expected:
            raise ValueError('Teacher-forced base and intervention rows do not match the schedule')
        for name in ('hidden','base_logits','centered_delta','qids'):
            block=batch[name]
            if len(block)!=len(expected) or not np.isfinite(block).all():
                raise ValueError(f'Invalid prefix capture {name}')
            if name not in arrays:
                arrays[name]=np.lib.format.open_memmap(scratch/f'{storage_name}_{name}.npy',mode='w+',
                                                     dtype=block.dtype,shape=(n,*block.shape[1:]))
            arrays[name][cursor:cursor+len(block)]=block
        cursor+=len(expected)
    for array in arrays.values():
        array.flush()
    return arrays


def check_prefix_split(calibration, audit, *, allow_same_questions=False):
    if not allow_same_questions:
        if {q for q, _, _ in calibration} & {q for q, _, _ in audit}:
            raise ValueError('Output amplitude calibration and audit share dev questions')
        return 'disjoint_questions'
    signatures = lambda block: {(int(q), tuple(tokens[:p])) for q, tokens, positions in block for p in positions}
    if signatures(calibration) & signatures(audit):
        raise ValueError('Output amplitude calibration and audit share an exact dev prefix')
    return 'same_questions_disjoint_exact_prefixes'



def fit_output_ladder(runtime, action, support_prefixes, dev_prefixes, out, *,
                      rank=8, ridge=.1, temperature=.6, provenance=None, audit_prefixes=None, allow_same_audit_questions=False):
    """Fit support coefficients once and match each predeclared controller on dev only."""
    from intervention_runtime import OutputIntervention
    from output_control_fit import (OutputController, PredictedLogitShift, fit_output_control,
                                    matched_scale, prefix_metrics, random_bias)

    if set(action) not in ({'steering'}, {'lowrank'}):
        raise ValueError('The teacher must be exactly one deep intervention')
    out.mkdir(parents=True,exist_ok=True)
    observed={}
    audit_split = (check_prefix_split(dev_prefixes, audit_prefixes, allow_same_questions=allow_same_audit_questions)
                   if audit_prefixes is not None else None)
    policies={'base':{}, 'deep':action}
    with tempfile.TemporaryDirectory(prefix='prefix_pairs_',dir=out) as scratch:
        train=capture_prefix_matrices(runtime,'support',support_prefixes,action,Path(scratch))
        train_clock=time.perf_counter()
        model=fit_output_control(train['hidden'],train['centered_delta'],train['qids'],ridge=ridge,rank=rank)
        fit_s=time.perf_counter()-train_clock
        if model.rank != rank:
            raise ValueError(f'Fit could not identify the requested rank {rank}')
        holdout=capture_prefix_matrices(runtime,'dev',dev_prefixes,action,Path(scratch))
        audit = None
        if audit_prefixes is not None:
            audit = capture_prefix_matrices(runtime,'dev',audit_prefixes,action,Path(scratch),storage_name='audit')
        constant=model.rank_zero()
        controls={'rank0_random':OutputController(constant.mean_hidden,random_bias(len(constant.mean_shift),SEED),
                                                constant.left,constant.right,{'rank':0,'seed':SEED}),
                  'rank0_fitted':constant, 'rank8_conditional':model}
        for name,controller in controls.items():
            predicted=PredictedLogitShift(controller,holdout['hidden'])
            inputs=(holdout['base_logits'],holdout['centered_delta'],predicted,holdout['qids'])
            calibration=matched_scale(*inputs,temperature=temperature)
            metrics=prefix_metrics(*inputs,temperature=temperature,scale=calibration['scale'])
            path=out/f'{name}.npz'
            controller.save(path,provenance=provenance,dtype=np.float32)
            policies[name]={'output_control':OutputIntervention(controller.mean_shift,
                    controller.left if controller.rank else None, controller.right if controller.rank else None,
                    controller.mean_hidden if controller.rank else None, scale=calibration['scale'])}
            observed[name]={'calibration':calibration,'metrics':metrics,'factors_sha256':digest(path)}
            if audit is not None:
                audit_shift=PredictedLogitShift(controller,audit['hidden'])
                measures=prefix_metrics(audit['base_logits'],audit['centered_delta'],audit_shift,audit['qids'],
                                         temperature=temperature,scale=calibration['scale'])
                teacher=measures['base_to_deep_kl']
                realized=measures['base_to_controller_kl']
                observed[name]['audit_calibration']={'matched': bool(teacher > 0 and .75*teacher <= realized <= 1.25*teacher),
                        'target_kl':teacher, 'controller_kl':realized, 'relative_tolerance':.25}
                observed[name]['audit_metrics']=measures
        atomic_json(out/'prefix_results.json',{'fit_panel':'support',
                    'calibration_panel':'dev_disjoint_calibration' if audit is not None else 'dev',
                    'audit_panel':'dev_disjoint_audit' if audit is not None else None,'audit_partition':audit_split,
                    'rank':rank,'ridge':ridge,'fit_wall_s':fit_s,'controls':observed,'provenance':provenance or {}})
    return policies, observed



def paired_ladder_generation(runtime, panel, qids, policies, *, cap=ABS_CAP, budget=POOL_CAP,
                             slots=4, ingress=16, temperature=.6):
    """Record the shared base prefix once and independently spend each suffix allowance."""
    settings={'cap':cap,'slots':slots,'ingress':ingress,'temperature':temperature}
    shared=generate_second_batch(runtime,panel,qids,{},budget=slots*cap,stream=660,**settings)
    continuations={name:generate_second_batch(runtime,panel,qids,action,budget=budget,stream=661,**settings)
                   for name,action in policies.items()}
    return {'shared_base':shared,'continuations':continuations}



def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--support-run',type=Path,required=True)
    parser.add_argument('--support-manifest',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    rows,sites=read_support(args.support_run,args.support_manifest)
    actions,fit=reasoning_candidates(rows,sites)
    args.out.mkdir(parents=True,exist_ok=True)
    np.savez(args.out/'steering_directions.npz',
             **{f'{name}_delta':vec for name, parameters in actions.items() for vec in parameters.values()})
    atomic_json(args.out/'steering_directions.json',fit | {'directions_sha256':digest(args.out/'steering_directions.npz'),
                'support_summary_sha256':digest(args.support_run/'summary.json'),
                'action_layers':{name: list(parameters) for name,parameters in actions.items()}})


if __name__=='__main__':
    main()
