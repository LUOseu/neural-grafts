#!/usr/bin/env python3
"""Support exposure and same-card held-out audit for Turn40 MATH GRPO."""

import argparse
from pathlib import Path
import random

from blackbox_factorial import paired
from formal_discovery import atomic_json,digest,read_json
from turn37_data import DEV_SHA,SUPPORT_SHA
from turn38_zero_preempt_audit import score
from turn39_math_audit import cluster_seeds
from turn39_merged_eval import PRIMARY,SECOND,seed_book
from turn40_data import load_panel
from turn40_math_eval import rl_cells


def schedule_indices(count,steps,per_step,seed):
    r=random.Random(seed)
    order=[]
    while len(order)<steps*per_step:
        block=list(range(count))
        r.shuffle(block)
        order.extend(block)
    return [order[i:i+per_step] for i in range(0,steps*per_step,per_step)]


def train_receipt(path,support,arm):
    c,s=read_json(path/'contract.json'),read_json(path/'summary.json')
    if (s['status']!='COMPLETE' or s['rollout_steps']!=30 or s['optimizer_updates']!=30 or s['rollouts']!=1920
            or c['arm']!=arm or c['task']!='math' or c['support_manifest_sha256']!=SUPPORT_SHA
            or c['support_exposure']!=120 or c['support_per_step']!=8 or c['group_size']!=8
            or c['temperature']!=.8 or c['kl_beta']!=.04 or c['cap_new_tokens']!=2048
            or not c['cap_reward_zero'] or c['rank']!=16 or digest(path/'contract.json')!=s['contract_sha256']):
        raise ValueError('Formal run differs from the specified support-only training experiment')
    steps=[]
    plan=schedule_indices(120,30,8,c['seed'])
    for i,group in enumerate(plan,1):
        f=path/f'step_{i:03d}.json'
        if digest(f)!=s['receipt_sha256'][f.name]:
            raise ValueError('Training step hash differs')
        r=read_json(f)
        if r['step']!=i or r['questions']!=[support[q]['source_row_id'] for q in group] or len(r['rewards'])!=64:
            raise ValueError('Trajectory step or question visitation plan differs')
        if r['old_live_values_checked']!=r['completion_tokens'] or len(r['updates'])!=1:
            raise ValueError('Stored policy log-prob coverage or fresh update count differs')
        steps.append(r)
    for f,h in s['checkpoint_sha256'].items():
        if digest(path/f)!=h:
            raise ValueError('Terminal PEFT checkpoint drift')
    return {'source_sha256':digest(path/'summary.json'),'contract':c,'timing':s['timing'],
            'epoch_training_rewards':[sum(sum(t['rewards']) for t in steps[i:i+15])/(15*64) for i in (0,15)],
            'epoch_completion_tokens':[sum(t['completion_tokens'] for t in steps[i:i+15]) for i in (0,15)],
            'reward_mixed_groups':sum(t['mixed_group_count'] for t in steps),
            'caps':sum(t['cap_count'] for t in steps),'step_time_s':[t['wall_s'] for t in steps],
            'peak_allocated_bytes':max(t['memory']['peak_allocated_bytes'] for t in steps),
            'peak_reserved_bytes':max(t['memory']['peak_reserved_bytes'] for t in steps),
            'peak_behavior_kl_nats':max(t['updates'][0]['kl_behavior_nats'] for t in steps)}


def validation_receipt(path,profile,arm,plan_fn=rl_cells):
    c,s=read_json(path/'contract.json'),read_json(path/'summary.json')
    if (s['status']!='COMPLETE' or c['dev_sha256']!=DEV_SHA or c['locked_loaded'] or c['enable_lora']
            or c['arm']!=arm or c['exit_fp32_hook'] or c['profile']!=profile
            or c['device']!=s['device']
            or digest(path/'contract.json')!=s['contract_sha256']):
        raise ValueError('Wrong merged no-LoRA dev evaluator contract')
    bank={}
    for seed,k,g in plan_fn(profile,arm):
        name=f'seed_{seed}/'+(f'greedy_k{k}' if g else f'sample_k{k}')
        f=path/f'{name}.json'
        if digest(f)!=s['receipts_sha256'][name]:
            raise ValueError('Evaluator receipt changed')
        r=read_json(f)
        if (r['preemptions']!=0 or r['seed_base']!=seed
                or [(q['q'],q['slot'],q['seed']) for q in r['rows']]!=seed_book(64,k,seed)):
            raise ValueError('A native dev cell violated its scheduler or sampling frame')
        bank[name]=score(r)|{'receipt_sha256':digest(f)}
    if set(bank)!=set(s['receipts_sha256']):
        raise ValueError('Unaccounted evaluator cells')
    return {'device':s['device'],'metrics':bank,'contract_sha256':digest(path/'contract.json'),
            'overlay_manifest_sha256':c['overlay_manifest_sha256']}


def analyze(evaluation,support,train_paths,arms):
    if len(arms)!=len(train_paths) or len(set(arms))!=len(arms):
        raise ValueError('Expected one training run for each distinct audited arm')
    q=load_panel(support,SUPPORT_SHA,'math')
    learned={name:train_receipt(path,q,name) for name,path in zip(arms,train_paths)}
    manifest_hashes={'base':None}
    for arm,path in zip(arms,train_paths):
        manifest=evaluation/'merged'/arm/'overlay_manifest.json'
        inputs=read_json(manifest)['inputs']
        adapter=path/'checkpoints/peft'
        if (inputs['depth']!=arm or inputs['scale_multiplier']!=1.
                or inputs['adapter_config_sha256']!=digest(adapter/'adapter_config.json')
                or inputs['adapter_tensor_sha256']!=digest(adapter/'adapter_model.safetensors')):
            raise ValueError('Merged manifest does not match the terminal arm checkpoint')
        manifest_hashes[arm]=digest(manifest)
    results={}
    for profile in ('low','k8','k12'):
        bank={arm:validation_receipt(evaluation/profile/arm/'eval',profile,arm) for arm in ('base',*arms)}
        if any(row['device']!=bank['base']['device'] for row in bank.values()):
            raise ValueError('Each profile must use an identical same-card native operating condition')
        if any(row['overlay_manifest_sha256']!=manifest_hashes[arm] for arm,row in bank.items()):
            raise ValueError('Native evaluation used an unexpected merged manifest')
        effects={}
        for arm in arms:
            for key,r in bank[arm]['metrics'].items():
                ref=bank['base']['metrics'][key]
                effects[f'{arm}/{key}_vs_base']=paired(r['correctness'],ref['correctness'])
            if profile!='k12':
                modes=[f'seed_{s}/sample_k{4 if profile=="low" else 8}' for s in (PRIMARY,SECOND)]
                effects[f'{arm}/both_seeds_vs_base']=cluster_seeds(
                    [bank[arm]['metrics'][m]['correctness'] for m in modes],
                    [bank['base']['metrics'][m]['correctness'] for m in modes])
                ref=bank['base']['metrics'][f'seed_{PRIMARY}/sample_k12']
                m=modes[0]
                v=bank[arm]['metrics'][m]
                effects[f'{arm}/primary_vs_same_card_base_k12']=paired(v['correctness'],ref['correctness'])|{
                    'wall_saving':1-v['wall_s']/ref['wall_s']}
        results[profile]={'arms':bank,'paired':effects}
    return {'status':'COMPLETE','train':learned,'dev':results}


def render(report):
    lines=['# MATH L5 merged GRPO · Dev64','',
           'Train rewards are in-sample. Grade diagnostics are same-card within each native profile and every audited evaluation reports 0 preemptions. '
           'Both seed streams use the same 64 question identities.','']
    for p,v in report['dev'].items():
        lines += ['## '+p,'','| Seed/mode | Arm | Accuracy | Strict | Coverage | Cap | Repetition | Wall s |',
                  '|---|---|---:|---:|---:|---:|---:|---:|']
        for arm,a in v['arms'].items():
            for k,m in a['metrics'].items():
                lines.append(f"| {k} | {arm} | {m['accuracy_pct']:.2f}% | {m['strict_pct']:.2f}% | "
                             f"{m['coverage_pct']:.2f}% | {m['truncated_count']} | {m['repetitions']} | {m['wall_s']:.2f} |")
        lines.append('')
    return '\n'.join(lines)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('eval','support','last4','full','out'):
        p.add_argument(f'--{key}',type=Path,required=True)
    p.add_argument('--last2',type=Path)
    a=p.parse_args()
    arms=['last4','full']+(['last2'] if a.last2 else [])
    paths=[a.last4,a.full]+([a.last2] if a.last2 else [])
    result=analyze(a.eval,a.support,paths,arms)
    atomic_json(a.out/'audit.json',result)
    (a.out/'audit.md').write_text(render(result))
