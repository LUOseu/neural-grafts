#!/usr/bin/env python3
"""Audit the support-only Turn42 schedule and summarize realized GRPO reward and cost."""

import argparse
from pathlib import Path
from statistics import mean

from formal_discovery import atomic_json, digest, read_json
from turn39_math_audit import cluster_seeds
from turn40_data import COUNTDOWN_SUPPORT_SHA, SUPPORT_SHA, load_panel
from turn40_grpo_train import optimizer_plan


TASKS = {
    'countdown': {'manifest':'countdown_support120.json','sha':COUNTDOWN_SUPPORT_SHA,
                  'steps':24,'per_step':5,'cap':1024,'mid_step':12},
    'math': {'manifest':'math_l5_support120.json','sha':SUPPORT_SHA,
             'steps':30,'per_step':8,'cap':2048,'mid_step':15},
}
ARMS = ('last2','last4','full')


def epoch_rewards(rows,ids,per_step):
    width = len(ids)//per_step
    complete = []
    for start in range(0,len(rows)-width+1,width):
        pairs = [(qid,sum(row['rewards'][i*8:(i+1)*8])/8)
                 for row in rows[start:start+width] for i,qid in enumerate(row['questions'])]
        if len(pairs)!=len(ids) or {q for q,_ in pairs}!=set(ids):
            raise ValueError('A complete epoch requires exact support coverage')
        lookup = dict(pairs)
        by_question = [lookup[q] for q in ids]
        complete.append({'epoch':len(complete)+1,'questions':len(ids),'reward_rate':mean(by_question),
                         'reward_by_question':by_question})
    paired = None
    if len(complete)>=2:
        paired = cluster_seeds([complete[1]['reward_by_question']],[complete[0]['reward_by_question']])
        paired.pop('seeds')
    return {'epochs':complete,'paired_epoch2_minus_epoch1':paired}


def validate_midpoint(path,summary,contract,steps):
    entry = summary.get('mid_checkpoint')
    n = contract['mid_checkpoint_step']
    reached = len(steps)>=n and not steps[n-1].get('kl_breach')
    if bool(entry)!=reached:
        raise ValueError('Midpoint receipt does not match the accepted rollout schedule')
    if not entry:
        return None
    relative = Path('checkpoints')/f'step_{n:03d}'
    manifest = path/relative/'manifest.json'
    r = read_json(manifest)
    if (entry['step']!=n or entry['path']!=str(relative) or digest(manifest)!=entry['manifest_sha256']
            or r['step']!=n or r['contract_sha256']!=summary['contract_sha256']
            or r['step_receipt_sha256']!=summary['receipt_sha256'][f'step_{n:03d}.json']
            or not {'peft/adapter_config.json','peft/adapter_model.safetensors','training_state.pt'}<=set(r['files_sha256'])):
        raise ValueError('Midpoint provenance differs from the immutable training receipts')
    return entry | {'certified_files':r['files_sha256']}


def summarize(path,task,arm,panel,*,lr=None):
    fit = path/'summary.json'
    if not fit.exists():
        state = path/'queue_status.json'
        return {'status':'PENDING','queue':read_json(state) if state.exists() else None}
    config = TASKS[task]
    contract_path = path/'contract.json'
    c = read_json(contract_path)
    s = read_json(fit)
    expected = {'task':task,'arm':arm,'steps':config['steps'],'support_per_step':config['per_step'],
                'support_manifest_sha256':config['sha'],'support_count':120,'support_exposure':120,
                'mid_checkpoint_step':config['mid_step'],'cap_new_tokens':config['cap'],'cap_reward_zero':True,
                'rank':16,'alpha':32,'group_size':8,'micro_reuse_updates':4,'kl_beta':.02,'max_policy_kl_nats':.15,
                'lr':lr if lr is not None else (.0001 if arm=='full' else .0003),
                'seed':40126,'temperature':.8,'top_p':1.,'top_k':0,
                'rollout_backend':'live','named_smoke_questions':[]}
    if (any(c.get(k)!=v for k,v in expected.items()) or digest(contract_path)!=s['contract_sha256']
            or s['status'] not in ('COMPLETE','EARLY_STOP_KL_LIMIT')):
        raise ValueError(f'Unexpected Turn42 fit recipe or terminal state: {path}')
    ids = [q['source_row_id'] for q in panel]
    plan = optimizer_plan(120,c['steps'],c['support_per_step'],c['seed'])
    count = s['rollout_steps']
    if not 1<=count<=len(plan):
        raise ValueError('Wrong receipt count')
    names = [f'step_{i:03d}.json' for i in range(1,count+1)]
    if set(names)!=set(s['receipt_sha256']):
        raise ValueError('Noncontiguous training receipts')
    rows = []
    history = []
    for i,name in enumerate(names):
        f = path/name
        row = read_json(f)
        reward = row['rewards']
        post = row['post_update_kl_nats']
        breach = row.get('kl_breach')
        stopped = i==count-1 and s['status']=='EARLY_STOP_KL_LIMIT'
        if (digest(f)!=s['receipt_sha256'][name] or row['step']!=i+1
                or row['questions']!=[ids[k] for k in plan[i]]
                or row['old_live_values_checked']!=row['completion_tokens']
                or len(reward)!=8*len(plan[i]) or set(reward)-{0,1}
                or bool(breach)!=stopped or (not stopped and (len(row['updates'])!=4 or not 0<=post<=.15))):
            raise ValueError(f'Invalid rollout receipt: {f}')
        rows.append(row)
        history.append({'step':i+1,'reward_rate':mean(reward),'truncation_rate':row['cap_count']/len(reward),
                        'trajectories':len(reward),'completion_tokens':row['completion_tokens'],
                        'mixed_question_groups':row['mixed_group_count'],'post_update_kl_nats':post,
                        'kl_before_each_optimizer_update':[u['kl_current_to_reference_nats'] for u in row['updates']],
                        'optimizer_s':sum(u['update_s'] for u in row['updates']),
                        'wall_s':row['wall_s'],'peak_allocated_bytes':row['memory']['peak_allocated_bytes'],
                        'kl_breach':breach})
    if (sum(len(r['updates']) for r in rows)!=s['optimizer_updates']
            or sum(len(r['rewards']) for r in rows)!=s['rollouts']
            or s['completion_tokens']!=sum(r['completion_tokens'] for r in rows)):
        raise ValueError('Summary totals do not match the measured training receipts')
    complete = s['status']=='COMPLETE'
    if (complete and (count!=len(plan) or s['optimizer_updates']!=4*len(plan) or not s['checkpoint_sha256'])) or (
            not complete and s['checkpoint_sha256']):
        raise ValueError('Unexpected export under the KL guard')
    effects = epoch_rewards(rows,ids,c['support_per_step'])
    return {'status':s['status'],'summary_sha256':digest(fit),'gpu_uuid':c['gpu_uuid'],'lr':c['lr'],
            'fit_gpu_h':s['timing']['allocated_gpu_h'],'timing':s['timing'],'steps':history,
            'peak_policy_kl_nats':s['peak_policy_kl_nats'],
            'truncation_rate':sum(r['cap_count'] for r in rows)/s['rollouts'],
            'reward_rate':sum(sum(r['rewards']) for r in rows)/s['rollouts'],
            'mid_checkpoint':validate_midpoint(path,s,c,rows),**effects}


def build(root,inputs):
    result = {}
    for task,c in TASKS.items():
        support = load_panel(inputs/c['manifest'],c['sha'],task)
        arms = {a:summarize(root/task/'fit'/a,task,a,support) for a in ARMS}
        contrasts = {}
        if arms['full']['status']=='COMPLETE':
            base = arms['full']['timing']['optimizer_s']
            contrasts = {a:{'optimizer_speedup':base/arms[a]['timing']['optimizer_s'],
                            'training_gpu_h_saving_fraction':1-arms[a]['fit_gpu_h']/arms['full']['fit_gpu_h']}
                         for a in ARMS[:-1] if arms[a]['status']=='COMPLETE'}
        result[task] = {'arms':arms,'completed_equal_schedule_vs_full':contrasts}
    return {'scope':'Nominally matched support exposure on separate RTX3090 boards. Rewards use in-sample rollouts. '
                    'Countdown has one pass, MATH has two. Epoch comparisons are paired by source question, '
                    'with fresh rollout randomness and with an evolving training policy.',
            'locked_split_used':False,'tasks':result}


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root','inputs','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    args = parser.parse_args()
    atomic_json(args.out,build(args.root,args.inputs))
