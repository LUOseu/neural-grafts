"""Batched-logit, fixed-prefix mechanism audit for the signed Track 2 cohort."""

from collections import defaultdict
import hashlib
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from formal_discovery import atomic_json, digest, read_json
from level5_dense_banks import stratified_positions

TEMPERATURES = (1.,.6)
ROW_CHUNK = 16
POSITIONS = 32
POSITION_SEED = 216119
TEACHERS = ('peft12','residual_plus','residual_minus')
REFERENCE = {'lora_rank0':'peft12','lora_rank8':'peft12',
             'residual_rank0':'residual_plus','residual_rank8':'residual_plus'}


def position_bank(shared, *, positions=POSITIONS):
    """First shared Base draw, equal stratification and no reads of answer labels."""
    schedules = []
    for q, group in enumerate(shared['questions']):
        row = group[0]
        if row['q'] != q or row['member'] != 0 or not row['token_ids']:
            raise ValueError('Missing initial ticket for a locked question')
        tokens = row['token_ids']
        marker = row['outcomes']['2048']['pre_boxed_step']
        if marker is not None and not 0 <= marker <= len(tokens):
            raise ValueError('Invalid pre-answer marker in shared ballot ledger')
        bound = max(1,len(tokens) if marker is None else marker)
        rng = np.random.default_rng(np.random.SeedSequence((POSITION_SEED,q)))
        offsets = stratified_positions(list(range(bound)),min(bound,positions),rng)
        schedules.append((q,tokens[:max(offsets)],offsets,marker is not None))
    return schedules


def weight_sha(runtime, wrapped, modules):
    from torch import uint8

    checksum = hashlib.sha256()
    for name in sorted(modules):
        layer = wrapped.get_base_model().get_submodule(name)
        if layer.merged:
            raise ValueError('The diagnostic requires the official adapter to stay unmerged')
        stored = layer.get_base_layer().weight.detach().contiguous().cpu().view(uint8)
        checksum.update(stored.numpy())
    return checksum.hexdigest()


def state_bank(runtime, wrapped, schedule, arms):
    q,tokens,offsets,_ = schedule
    torch, model = runtime.torch, runtime.model
    prompt = runtime.tokenizer(runtime.prompts['test'][q],add_special_tokens=False).input_ids
    start = len(prompt)-1
    if start < 0 or len(prompt)+len(tokens)>model.config.max_position_embeddings:
        raise ValueError('Invalid locked teacher-forced prompt length')
    ids = torch.tensor([prompt+tokens],device=runtime.device)
    mask = torch.ones_like(ids)
    selected = torch.tensor([start+p for p in offsets],device=runtime.device)

    def states():
        return model.model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state[0,selected]

    with wrapped.disable_adapter():
        results = {'base':states()}
        for name in ('residual_plus','residual_minus'):
            with runtime._teacher_steering(arms[name]['action']['steering'],start):
                results[name] = states()
    results['peft12'] = states()
    with wrapped.disable_adapter():
        restored = states()
    return results, restored


def causal_rows(runtime, wrapped, states, restored, arms):
    torch = runtime.torch
    head = wrapped.get_base_model().get_output_embeddings()
    if not torch.equal(states['base'],restored):
        raise ArithmeticError('Same-prefix PEFT/residual disable did not restore Base latent states')
    tracked = defaultdict(list)
    for start in range(0,len(restored),ROW_CHUNK):
        sl = slice(start,start+ROW_CHUNK)
        base_hidden = states['base'][sl]
        raw = {arm:head(states[arm][sl]).float() for arm in ('base',*TEACHERS)}
        for name in REFERENCE:
            output = arms[name]['action']['output_control']
            with runtime._interventions(output_control=output):
                raw[name] = head(base_hidden).float()
        base_token = raw['base'].argmax(dim=-1)
        teacher_token = {name:raw[name].argmax(dim=-1) for name in TEACHERS}
        for temp in TEMPERATURES:
            probabilities = {name:torch.log_softmax(logits/temp,dim=-1) for name,logits in raw.items()}
            p0 = probabilities['base'].exp()
            entropy = -(p0*probabilities['base']).sum(dim=-1)
            for name in (*TEACHERS,*REFERENCE):
                move = (p0*(probabilities['base']-probabilities[name])).sum(dim=-1).clamp_min(0)
                token = raw[name].argmax(dim=-1)
                flip = token != base_token
                if name in REFERENCE:
                    ref = REFERENCE[name]
                    target = probabilities[ref]
                    target_kl = (target.exp()*(target-probabilities[name])).sum(dim=-1).clamp_min(0)
                    restored_flip = (teacher_token[ref] != base_token) & (token == teacher_token[ref])
                else:
                    target_kl = torch.zeros_like(move)
                    restored_flip = torch.zeros_like(flip)
                tracked[(temp,name)].append(torch.stack((move,entropy,flip,target_kl,restored_flip),dim=1).cpu().numpy())
    return {k:np.concatenate(v) for k,v in tracked.items()}


def summarize(parts):
    rows = np.concatenate(parts)
    mean = np.mean([part.astype(np.float64).mean(axis=0) for part in parts],axis=0)
    movement = rows[:,0].astype(np.float64)
    descending = np.sort(movement)[::-1]
    tails = {f'largest_{p}_pct_mass_share':float(descending[:math.ceil(len(rows)*p/100)].sum()/max(movement.sum(),1e-300))
             for p in (1,5)}
    rng = np.random.default_rng(142819)
    sample = rng.integers(0,len(parts),size=(5000,len(parts)))
    perq = np.asarray([part[:,0].mean() for part in parts],dtype=np.float64)
    return {'questions':len(parts),'positions':len(rows),'base_to_arm_kl':float(mean[0]),
        'base_to_arm_paired_95':np.quantile(perq[sample].mean(axis=1),[.025,.975]).tolist(),
        'base_entropy':float(mean[1]),'argmax_flips':int(rows[:,2].sum()),'teacher_to_arm_kl':float(mean[3]),
        'teacher_flips_recovered':int(rows[:,4].sum()),'positions_per_question':[len(p) for p in parts],
        'kl_quantiles':dict(zip(('p50','p90','p95','p99','max'),np.quantile(movement,[.5,.9,.95,.99,1]).tolist())),
        'kl_tail':tails,'question_mean_kl':perq.tolist()}


def measure_locked_prefixes(runtime,wrapped,shared,arms,out):
    destination = out/'fixed_prefix.json'
    bank = position_bank(shared)
    if len(bank) != 256:
        raise ValueError('Fixed-prefix audit must cover all 256 locked questions')
    identifier = {'shared_summary_sha256':shared['summary_sha256'],'code_sha256':digest(Path(__file__)),
                  'arm_sha256':{name:arm['sha256'] for name,arm in arms.items()}}
    if destination.is_file():
        if read_json(destination)['identity'] != identifier:
            raise ValueError('Archived fixed-prefix diagnostic changed study identity')
        return
    start = perf_counter()
    modules = arms['peft12']['action']['lowrank']
    before = weight_sha(runtime,wrapped,modules)
    schedule_sha = hashlib.sha256()
    scalar_rows = defaultdict(list)
    with runtime.torch.inference_mode():
        for q,tokens,offsets,marked in bank:
            schedule_sha.update(np.asarray([q,len(tokens),*tokens,len(offsets),*offsets],dtype='<i8').tobytes())
            states, restored = state_bank(runtime,wrapped,(q,tokens,offsets,marked),arms)
            for key,rows in causal_rows(runtime,wrapped,states,restored,arms).items():
                if not np.isfinite(rows).all():
                    raise ValueError('Locked fixed-prefix intervention emitted non-finite diagnostics')
                scalar_rows[key].append(rows)
            if (q+1)%8 == 0:
                atomic_json(out/'fixed_prefix_progress.json',{'questions':q+1,'total':256})
    after = weight_sha(runtime,wrapped,modules)
    if before != after:
        raise ArithmeticError('Official unmerged PEFT base weight bytes did not restore')
    results = {str(t):{name:summarize(scalar_rows[t,name]) for name in (*TEACHERS,*REFERENCE)} for t in TEMPERATURES}
    for rows in results.values():
        for label,target in REFERENCE.items():
            impact = rows[target]['argmax_flips']
            rows[label]['teacher'] = target
            rows[label]['teacher_argmax_flips'] = impact
            rows[label]['teacher_flip_recovery'] = rows[label]['teacher_flips_recovered']/impact if impact else None
    atomic_json(destination,{'status':'COMPLETE','identity':identifier,'projection_row_chunk':ROW_CHUNK,
        'restoration':{'all_same_prefix_hidden_states_exact':True,'unmerged_weight_sha256_before':before,
                       'unmerged_weight_sha256_after':after},
        'prefix_bank':{'scope':'slot zero pre-answer, never read labels to choose offsets','sha256':schedule_sha.hexdigest(),
                       'questions':len(bank),'questions_with_box':sum(marked for _,_,_,marked in bank),
                       'positions':sum(len(offsets) for _,_,offsets,_ in bank),'maximum_positions_per_question':POSITIONS},
        'kl_scope':'Untruncated vocabulary, teacher forcing, raw T1 and T=.6 reported separately.',
        'diagnostic_wall_s':perf_counter()-start,'metrics':results})
