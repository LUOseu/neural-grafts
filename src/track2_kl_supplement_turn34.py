#!/usr/bin/env python3
"""Audit directed teacher-to-Base/Rank-0/Rank-8 KL on the exact Track2 prefix bank."""

import argparse
from collections import defaultdict
import hashlib
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from formal_discovery import atomic_json, digest, read_json
from intervention_runtime import InterventionRuntime
from level5_locked_track2 import (BASE_CONFIG, CAP, GENERATION_CONFIG, ROOTS, SEED,
                                  check_release, frozen_artifacts, verify_peft, with_official_adapter)
from level5_locked_track2_prefix import ROW_CHUNK, TEMPERATURES, position_bank, state_bank, weight_sha
from level5_locked_track2_split import shared_bank

ARCHIVE_SHA = '74a1feedfd488cc3307e2e6e84f35b521216ade538982d40979c9ee0a7e5a2d7'
FREEZE_SHA = 'd039526fff98cd65e581baad8c049a2dba6d115c57cd6819763feb28fe0e9d86'
GPU_UUID = 'GPU-12f867e4-0321-d796-ac8d-d5e97883d1f0'
TEACHERS = {'peft12':('lora_rank0','lora_rank8'),'residual_plus':('residual_rank0','residual_rank8')}
TARGETS = ('base','rank0','rank8')
SEED_BOOTSTRAP = 341723
DRAW_COUNT = 10000
PREFIX = 'TRACK2_KL_TURN34'


def schedule_sha(bank):
    checksum = hashlib.sha256()
    for q,tokens,offsets,_ in bank:
        checksum.update(np.asarray([q,len(tokens),*tokens,len(offsets),*offsets],dtype='<i8').tobytes())
    return checksum.hexdigest()


def paired_effects(rows, *, draws=DRAW_COUNT):
    rows = np.asarray(rows,dtype=np.float64)
    if (rows.ndim!=2 or rows.shape[1]!=6 or not len(rows) or draws<1 or
            not np.isfinite(rows).all() or np.any(rows<0) or np.any(rows[:,4:]>rows[:,3,None]) or
            not np.array_equal(rows[:,3:],np.floor(rows[:,3:]))):
        raise ValueError('Expected finite aligned question metrics and legitimate recovered flip counts')
    sample = np.random.default_rng(SEED_BOOTSTRAP).integers(0,len(rows),size=(draws,len(rows)))
    kl = rows[:,:3].mean(axis=0)
    rec = np.column_stack((np.zeros(len(rows)),rows[:,4:]))
    counts = rec.sum(axis=0).astype(int)
    total = int(rows[:,3].sum())
    n_flips = rows[sample,3].sum(axis=1)
    eligible = n_flips>0
    ci = lambda x: np.quantile(x,[.025,.975]).tolist()
    results_kl,results_rec,recovered = {},{},{}
    for axis,name in enumerate(TARGETS):
        recovered[name] = {'count':int(counts[axis]),'rate_pct':100*int(counts[axis])/total if total else None,
            'question_bootstrap_95_pct':ci(100*rec[:,axis][sample][eligible].sum(axis=1)/n_flips[eligible])
                                        if eligible.any() else None}
        if name=='rank8':
            break
        delta = rows[:,2]-rows[:,axis]
        rec_delta = rec[:,2]-rec[:,axis]
        results_kl[f'rank8_vs_{name}'] = {'delta_nats':float(delta.mean()),
            'question_bootstrap_95_nats':ci(delta[sample].mean(axis=1)),
            'relative_kl_reduction_pct':float(-100*delta.mean()/kl[axis]) if kl[axis]>0 else None}
        results_rec[f'rank8_vs_{name}'] = {'delta_count':int(counts[2]-counts[axis]),
            'delta_pp':100*int(counts[2]-counts[axis])/total if total else None,
            'question_bootstrap_95_pp':ci(100*rec_delta[sample][eligible].sum(axis=1)/n_flips[eligible])
                                       if eligible.any() else None}
    return {'kl_D_to':dict(zip(TARGETS,kl.tolist())),'paired_kl':results_kl,'teacher_flips':total,
            'recovered':recovered,'paired_recovery':results_rec,'questions':len(rows),'boot_draws':draws,
            'bootstrap_seed':SEED_BOOTSTRAP,'draws_with_teacher_flips':int(eligible.sum())}


def measure_rows(runtime,wrapped,states,restored,arms):
    torch = runtime.torch
    head = wrapped.get_base_model().get_output_embeddings()
    if not torch.equal(states['base'],restored):
        raise ArithmeticError('Attention-block controls did not restore the Base latent states bit-for-bit')
    output = defaultdict(list)
    for i in range(0,len(restored),ROW_CHUNK):
        sl = slice(i,i+ROW_CHUNK)
        h = states['base'][sl]
        base = head(h).float()
        base_id = base.argmax(dim=-1)
        for teacher,(rank0,rank8) in TEACHERS.items():
            teacher_logits = head(states[teacher][sl]).float()
            teacher_id = teacher_logits.argmax(dim=-1)
            teacher_flip = teacher_id != base_id
            controls = []
            for name in (rank0,rank8):
                with runtime._interventions(output_control=arms[name]['action']['output_control']):
                    controls.append(head(h).float())
            control_ids = [x.argmax(dim=-1) for x in controls]
            recovered = [teacher_flip & (x==teacher_id) for x in control_ids]
            arm_flips = [x!=base_id for x in control_ids]
            for temp in TEMPERATURES:
                p = torch.log_softmax(teacher_logits/temp,dim=-1)
                q = [torch.log_softmax(x/temp,dim=-1) for x in (base,*controls)]
                d_kl = [(p.exp()*(p-y)).sum(dim=-1).clamp_min(0) for y in q]
                original_forward = [(q[0].exp()*(q[0]-y)).sum(dim=-1).clamp_min(0) for y in (p,*q[1:])]
                output[str(temp),teacher].append(torch.stack((*d_kl,teacher_flip,*recovered,
                    *original_forward,*arm_flips),dim=1).cpu().numpy())
    return {key:np.concatenate(value) for key,value in output.items()}


def check_archive(rows, archived, temp,teacher):
    frozen = archived['metrics'][temp]
    rank0,rank8 = TEACHERS[teacher]
    positions = sum(len(part) for part in rows)
    for j,name in enumerate((teacher,rank0,rank8)):
        source = frozen[name]
        old_q_means = np.asarray(source['question_mean_kl'])
        q_means = np.asarray([float(x[:,6+j].mean()) for x in rows])
        if (len(rows)!=256 or positions!=source['positions'] or
                source['argmax_flips']!=int(sum(x[:,(3,9,10)[j]].sum() for x in rows)) or
                not np.allclose(q_means,old_q_means,rtol=2e-6,atol=1e-8)):
            raise ArithmeticError(f'Frozen per-question Base-relative check failed for {temp}/{name}')
        if j and (source['teacher_flips_recovered']!=int(sum(x[:,3+j].sum() for x in rows)) or
                  not np.isclose(np.mean([x[:,j].astype(np.float64).mean() for x in rows]),
                                 source['teacher_to_arm_kl'],rtol=2e-6,atol=1e-8)):
            raise ArithmeticError(f'Frozen teacher-to-controller KL or recovery count changed for {temp}/{name}')


def prepared_inputs(args):
    original = args.root/'results/math_l5_locked_turn29_track2'
    old = original/'fixed_prefix.json'
    if digest(old)!=ARCHIVE_SHA:
        raise ValueError('Sealed original Track2 diagnostic SHA-256 differs')
    archived = read_json(old)
    inputs = args.root/'math_l5_locked_turn29/inputs'
    signed,manifest = check_release(inputs/'math_l5_locked_protocol_turn29.json',FREEZE_SHA,
                                   inputs/'math_l5_locked256_turn29.json')
    prompts = [{k:q[k] for k in ('source_row_id','messages')} for q in manifest['test']]
    shared,_ = shared_bank(original/'shared',prompts,signed['locked_manifest_sha256'],FREEZE_SHA)
    bank = position_bank(shared)
    arms = frozen_artifacts({role:args.release/'artifacts'/role for role in ROOTS},signed['artifact_sha256'])
    identity = {'turn33_fixed_prefix_receipt_sha256':ARCHIVE_SHA,'freeze_sha256':FREEZE_SHA,
        'shared_summary_sha256':shared['summary_sha256'],'prefix_bank_sha256':schedule_sha(bank),
        'original_prefix_code_sha256':digest(args.release/'level5_locked_track2_prefix.py'),
        'arm_sha256':{name:r['sha256'] for name,r in arms.items()},
        'source_manifest_sha256':signed['locked_manifest_sha256'],'supplement_code_sha256':digest(Path(__file__))}
    if (identity['shared_summary_sha256']!=archived['identity']['shared_summary_sha256'] or
            identity['prefix_bank_sha256']!=archived['prefix_bank']['sha256'] or
            identity['original_prefix_code_sha256']!=archived['identity']['code_sha256'] or
            identity['arm_sha256']!=archived['identity']['arm_sha256'] or len(bank)!=256 or
            sum(len(p) for _,_,p,_ in bank)!=8192 or not archived['restoration']['all_same_prefix_hidden_states_exact']):
        raise ValueError('Prefix bank membership, frozen directions, or lineage changed')
    return prompts,bank,arms,identity,archived


def forbid_generation(*_args,**_kwargs):
    raise RuntimeError('This authorized supplement permits only a fixed-bank forward pass')


def run(args):
    prompts,bank,arms,identity,archived = prepared_inputs(args)
    official = args.root/'official_peft_dev64_turn27'
    model = Path('/data/share/model_weight/qwen/Qwen2.5-7B-Instruct')
    if (digest(model/'config.json')!=BASE_CONFIG or digest(model/'generation_config.json')!=GENERATION_CONFIG):
        raise ValueError('BKS model differs from original Track2 checkpoint')
    torch,versions = verify_peft(official/'src',official/'peft_source.json')
    args.out.mkdir(parents=True,exist_ok=True)
    if args.preflight:
        atomic_json(args.out/'preflight.json',{'status':'PASS','identity':identity,'runtime':versions,
            'questions':len(bank),'positions':8192,'authorization':'Turn 34 fixed-bank-only, no new policies'})
        return
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=GPU_UUID or torch.cuda.device_count()!=1:
        raise RuntimeError('Expected the reserved BKS GPU2 UUID')
    start = perf_counter()
    runtime = InterventionRuntime({'model':str(model),'official_checkout':str(official/'judge'),'task':'math_pilot',
                                  'seed':SEED,'max_tokens':CAP},{'support':[],'dev':[],'test':prompts},layers=(14,),
                                  messages=lambda p:p['messages'],score=forbid_generation)
    runtime.generate = forbid_generation
    modules = arms['peft12']['action']['lowrank']
    wrapped,meta = with_official_adapter(runtime.model,modules)
    if wrapped.get_base_model() is not runtime.model or any(x['merged'] for x in meta.values()):
        raise RuntimeError('Fixed prefix supplement requires the original unmerged PEFT runtime')
    before = weight_sha(runtime,wrapped,modules)
    if before!=archived['restoration']['unmerged_weight_sha256_before']:
        raise ArithmeticError('Frozen BKS base weight fingerprint changed')
    rows = defaultdict(list)
    start_measure = perf_counter()
    with torch.inference_mode():
        for q,*trace in bank:
            states,restore = state_bank(runtime,wrapped,(q,*trace),arms)
            for key,values in measure_rows(runtime,wrapped,states,restore,arms).items():
                rows[key].append(values)
            if (q+1)%16==0:
                atomic_json(args.out/'progress.json',{'status':'MEASURING','questions':q+1,'total_questions':256})
    after = weight_sha(runtime,wrapped,modules)
    if before!=after or after!=archived['restoration']['unmerged_weight_sha256_after']:
        raise ArithmeticError('Unmerged base weight bytes did not restore')
    report = defaultdict(dict)
    for (temp,teacher),grids in rows.items():
        check_archive(grids,archived,temp,teacher)
        by_q = np.stack([np.r_[g[:,:3].astype(np.float64).mean(axis=0),g[:,3:6].sum(axis=0)] for g in grids])
        report[temp][teacher] = paired_effects(by_q)|{
            'per_question_rows':by_q.tolist(),'columns':['kl_D_to_base','kl_D_to_rank0','kl_D_to_rank8',
                     'teacher_flips','rank0_flips_recovered','rank8_flips_recovered']}
    final = {'status':'COMPLETE','scope':'Original fixed prompt prefixes only, no sampling, generation, scoring or controller refit',
        'identity':identity,'runtime':versions|{'gpu_uuid':GPU_UUID,'gpu':torch.cuda.get_device_name(0)},
        'prefix_bank':archived['prefix_bank'],'raw_temperatures':[1.,.6],
        'restoration':{'base_pre_post_exact_all_questions':True,'base_weight_sha256_before':before,
                       'base_weight_sha256_after':after,'original_archive_per_question_replay_verified':True},
        'metrics':dict(report),'diagnostic_wall_s':perf_counter()-start_measure,'total_wall_s':perf_counter()-start}
    atomic_json(args.out/f'{PREFIX}.json',final)
    (args.out/f'{PREFIX}.md').write_text(render(final))
    names = [f'{PREFIX}.{extension}' for extension in ('json','md')]
    (args.out/f'{PREFIX}.sha256').write_text(''.join(f'{digest(args.out/n)}  {n}\n' for n in names))
    atomic_json(args.out/'progress.json',{'status':'COMPLETE','questions':256,'total_questions':256})


def render(data):
    lines = ['# Qwen MATH L5 冻结前缀 KL 补测','',
        '仅在原 BKS GPU2 的 256 题、8,192 个冻结前缀做前向。完整词表，分别使用原始 T=1.0 和 T=.6。',
        f'前缀 SHA-256 `{data["identity"]["prefix_bank_sha256"]}`。基座隐状态与被挂接权重均逐位恢复，原回执中的逐题正向 KL 和翻转计数已交叉核验。',
        '', '| T | 教师 D | KL(D‖Base) | KL(D‖Rank-0) | KL(D‖Rank-8) | Rank-8−Base [95% CI] | Rank-8−Rank-0 [95% CI] |',
        '|---:|---|---:|---:|---:|---|---|']
    for t,teachers in data['metrics'].items():
        for name,r in teachers.items():
            kl = r['kl_D_to']
            pairs = [r['paired_kl'][f'rank8_vs_{x}'] for x in ('base','rank0')]
            effects = [f'{p["delta_nats"]:+.6f} [{p["question_bootstrap_95_nats"][0]:+.6f}, {p["question_bootstrap_95_nats"][1]:+.6f}]' for p in pairs]
            lines.append(f'| {t} | {name} | {kl["base"]:.6f} | {kl["rank0"]:.6f} | {kl["rank8"]:.6f} | {effects[0]} | {effects[1]} |')
    lines += ['', '| T | 教师 | 教师 argmax 变化 | Rank-0 恢复 | Rank-8 恢复 | Rank-8−Base pp [95% CI] | Rank-8−Rank-0 pp [95% CI] |',
              '|---:|---|---:|---:|---:|---|---|']
    for t,teachers in data['metrics'].items():
        for name,r in teachers.items():
            r0,r8 = (r['recovered'][x]['count'] for x in ('rank0','rank8'))
            pairs = [r['paired_recovery'][f'rank8_vs_{x}'] for x in ('base','rank0')]
            effects = [f'{p["delta_pp"]:+.2f} [{p["question_bootstrap_95_pp"][0]:+.2f}, {p["question_bootstrap_95_pp"][1]:+.2f}]' for p in pairs]
            lines.append(f'| {t} | {name} | {r["teacher_flips"]} | {r0} | {r8} | {effects[0]} | {effects[1]} |')
    return '\n'.join(lines+['','KL 采用同题内平均后每题等权。恢复率以同一教师的 argmax 变化为分母。区间按题配对重抽 10,000 次。',
        '固定前缀协议不涉及自由生成或新策略。',''])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root','release','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--preflight',action='store_true')
    run(parser.parse_args())


if __name__=='__main__':
    main()
