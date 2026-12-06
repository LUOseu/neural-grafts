#!/usr/bin/env python3
"""Validate Turn43 formal fits and their midpoint provenance before physical BF16 merge."""

import argparse
from pathlib import Path

from formal_discovery import atomic_json, digest, read_json
from turn37_data import MODEL_SHA
from turn39_checkpoint_merge import file_sha256
from turn40_checkpoint_merge import TAIL_DEPTHS, TARGETS, staged_overlay
from turn40_data import load_panel
from turn40_math_audit import schedule_indices
from turn41_merge import FIT_BATCH_QUESTIONS, FIT_STEPS, MAX_POLICY_KL, SUPPORT_SHAS, TOKEN_CAPS, merge_gate
from turn42_merge import MIDPOINT, verify_midpoint


PLANS={('math','last8'):(0,.0002),('math','last14'):(1,.00015),('countdown','last8'):(3,.0002)}


def read_fit(fit, task, arm, support):
    physical, lr = PLANS[task,arm]
    steps, per_step = FIT_STEPS[task], FIT_BATCH_QUESTIONS[task]
    cpath, spath=fit/'contract.json', fit/'summary.json'
    contract, summary = read_json(cpath), read_json(spath)
    expected = {'task':task,'arm':arm,'rank':16,'alpha':32,'group_size':8,'steps':steps,'support_per_step':per_step,
                'cap_new_tokens':TOKEN_CAPS[task],'cap_reward_zero':True,'support_count':120,'support_exposure':120,
                'support_manifest_sha256':SUPPORT_SHAS[task],'temperature':.8,'kl_beta':.02,'micro_reuse_updates':4,
                'max_policy_kl_nats':MAX_POLICY_KL,'model_config_sha256':MODEL_SHA,'top_p':1.,'top_k':0,
                'rollout_backend':'live','mid_checkpoint_step':MIDPOINT[task],'seed':40126,'lr':lr,
                'layers':list(range(28-TAIL_DEPTHS[arm],28))}
    status=summary['status']
    total=summary['rollout_steps']
    done=status=='COMPLETE'
    if (any(contract[k]!=v for k,v in expected.items()) or set(contract['target_modules'])!=TARGETS
            or contract['named_smoke_questions'] or contract.get('gradient_spectrum_only')
            or summary['contract_sha256']!=file_sha256(cpath) or status not in ('COMPLETE','EARLY_STOP_KL_LIMIT')
            or not 0<total<=steps or (done and (total!=steps or summary['optimizer_updates']!=steps*4))):
        raise ValueError('Fit differs from the declared Turn43 formal recipe')
    seed_plan = schedule_indices(120,steps,per_step,contract['seed'])
    questions = load_panel(support,SUPPORT_SHAS[task],task,'support')
    token_count=0
    update_count=0
    for i,indices in enumerate(seed_plan[:total],1):
        name=f'step_{i:03d}.json'
        path=fit/name
        step=read_json(path)
        rows=step['samples']
        old_tokens=sum(len(r['completion']) for r in rows)
        stopped=not done and i==total
        if (summary['receipt_sha256'][name]!=file_sha256(path) or step['step']!=i
                or step['questions']!=[questions[j]['source_row_id'] for j in indices]
                or step['old_live_values_checked']!=old_tokens or step['completion_tokens']!=old_tokens
                or len(step['rewards'])!=8*per_step or len(rows)!=len(step['rewards'])
                or any(reward not in (0.,1.) or (sample['finish_reason']=='length' and reward)
                       or not 0<len(sample['completion'])<=TOKEN_CAPS[task]
                       for sample,reward in zip(rows,step['rewards']))
                or bool(step.get('kl_breach'))!=stopped
                or (not stopped and (not 0<=step['post_update_kl_nats']<=MAX_POLICY_KL
                                     or [u['inner_update'] for u in step['updates']]!=[1,2,3,4]))):
            raise ValueError(f'Turn43 immutable support, rollout, KL, or update receipt mismatch at {path}')
        token_count+=old_tokens
        update_count+=len(step['updates'])
    if (summary['completion_tokens']!=token_count or summary['optimizer_updates']!=update_count
            or summary['rollouts']!=total*per_step*8):
        raise ValueError('Fit totals disagree with the immutable step ledger')
    source = {'fit_summary_sha256':digest(spath),'fit_contract_sha256':digest(cpath),'train_gpu':physical,
              'train_gpu_uuid':contract['gpu_uuid'],'verified_support_visits':total*per_step,
              'midpoint':verify_midpoint(fit,summary,contract,task),'role':'terminal_only'}
    if not done:
        if summary['checkpoint'] is not None or summary['checkpoint_sha256']:
            raise ValueError('A KL-stopped run has an inadmissible terminal checkpoint')
        return source,summary,None
    adapter=fit/'checkpoints/peft'
    expected_names={f'checkpoints/peft/{x}' for x in ('adapter_config.json','adapter_model.safetensors','README.md')}
    if set(summary['checkpoint_sha256'])!=expected_names:
        raise ValueError('Incomplete official terminal PEFT checkpoint inventory')
    for name, want in summary['checkpoint_sha256'].items():
        if file_sha256(fit/name)!=want:
            raise ValueError(f'Turn43 terminal checkpoint drift at {name}')
    return source,summary,adapter


def stage(fit, out, base, task, arm, support):
    source,summary,adapter=read_fit(fit,task,arm,support)
    gate=fit/'merge_gate.json'
    if adapter is None:
        atomic_json(gate,source | {'status':'BLOCKED_TRAINING','fit_status':summary['status']})
        return 4
    overlay=staged_overlay(base,adapter,out,arm)
    diagnostics=merge_gate(overlay['targets'])
    atomic_json(gate,source | diagnostics | {'status':'COMPLETE','rounding_rule':'reporting_only',
                'rounding_target_met':diagnostics['status']=='COMPLETE',
                'overlay_manifest_sha256':digest(out/'overlay_manifest.json'),
                'adapter_tensor_sha256':overlay['inputs']['adapter_tensor_sha256'],
                'overlay_published':True,'generation_cpu_wall_s':overlay['generation_cpu_wall_s']})
    return 0


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('base','fit','out','support'):
        parser.add_argument(f'--{name}',type=Path,required=True)
    parser.add_argument('--task',choices=('math','countdown'),required=True)
    parser.add_argument('--arm',choices=('last8','last14'),required=True)
    args=parser.parse_args()
    raise SystemExit(stage(args.fit,args.out,args.base,args.task,args.arm,args.support))
