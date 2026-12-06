#!/usr/bin/env python3
"""Seal Turn41 support-only fits and same-card, non-preempted Dev64 comparisons."""

import argparse
import math
from pathlib import Path
from statistics import mean

from audit_turn38_countdown import paired_outcomes
from audit_turn40_countdown import check_step as check_countdown_step
from audit_turn40_countdown import read_eval as read_countdown_eval
from blackbox_factorial import paired
from formal_discovery import atomic_json, digest, read_json
from turn37_data import DEV_SHA as MATH_DEV_SHA
from turn38_countdown import TOKENIZER_SHA
from turn39_countdown import DEV_SHA as COUNTDOWN_DEV_SHA
from turn39_countdown_eval import MODES
from turn39_math_audit import cluster_seeds
from turn39_merged_eval import PRIMARY, SECOND
from turn40_countdown_data import judges
from turn40_data import load_panel
from turn40_math_audit import schedule_indices, validation_receipt
from turn41_math_eval import cells
from turn41_merge import EVAL_ARMS, MAX_POLICY_KL, MAX_ROUNDING_RATIO, SUPPORT_SHAS, verified_fit


DEV_SHAS = {'countdown': COUNTDOWN_DEV_SHA, 'math': MATH_DEV_SHA}


def summarize_fit(run, task, arm, support, decode):
    folder = run/'fit'/arm
    provenance, summary, adapter = verified_fit(folder, task, arm, False)
    state = read_json(folder/'merge_gate.json')
    if any(state[key] != value for key,value in provenance.items()):
        raise ValueError('The merge gate does not match this exact fit and checkpoint')
    if adapter is None and state['status'] != 'BLOCKED_TRAINING':
        raise ValueError('An incomplete training run cannot publish an overlay')
    accepted = state['status'] == 'COMPLETE'
    if state['status'] not in ('COMPLETE', 'BLOCKED_TRAINING', 'BLOCKED_BF16_ROUNDING'):
        raise ValueError('Cannot audit a nonterminal physical merge')
    if accepted:
        manifest = run/'merged'/arm/'overlay_manifest.json'
        if (not state['overlay_published'] or not 0 <= state['rounding_to_delta_rms'] < MAX_ROUNDING_RATIO
                or state['overlay_manifest_sha256'] != digest(manifest)):
            raise ValueError('An unaccepted physical merge entered the evaluation set')
    contract = read_json(folder/'contract.json')
    ids = [q['source_row_id'] for q in support]
    source = dict(zip(ids, support))
    schedule = schedule_indices(len(support), contract['steps'], contract['support_per_step'], contract['seed'])
    rows = []
    for i in range(1, summary['rollout_steps']+1):
        entry = folder/f'step_{i:03d}.json'
        row = read_json(entry)
        wanted = [ids[q] for q in schedule[i-1]]
        if (digest(entry) != summary['receipt_sha256'][entry.name] or row['step'] != i or row['questions'] != wanted
                or row['old_live_values_checked'] != row['completion_tokens']
                or len(row['rewards']) != len(wanted)*8 or not all(r in (0.,1.) for r in row['rewards'])):
            raise ValueError('Training question exposure, reward or exact behavior log-prob receipt changed')
        if task == 'countdown' and not row.get('kl_breach'):
            check_countdown_step(row | {'updates': row['updates'][:1]}, i, wanted, contract['cap_new_tokens'], source, decode)
        for update in row['updates']:
            if (not math.isfinite(update['grad_norm']) or not 0 <= update['clipped_token_fraction'] <= 1
                    or not -.000001 <= update['kl_current_to_reference_nats'] <= MAX_POLICY_KL):
                raise ValueError('A recorded optimizer update did not satisfy the KL or finite-gradient gate')
        rows.append(row)
    if (sum(len(row['updates']) for row in rows) != summary['optimizer_updates']
            or sum(row['completion_tokens'] for row in rows) != summary['completion_tokens']):
        raise ValueError('Turn41 training totals differ from immutable steps')
    groups_per_epoch = len(support)//contract['support_per_step']
    history = [{'step':r['step'],'questions':r['questions'],'reward':r['mean_reward'],
                'mixed_group_count':r['mixed_group_count'],'capped':r['cap_count'],'completion_tokens':r['completion_tokens'],
                'post_update_kl_nats':r['post_update_kl_nats'],'kl_breach':r.get('kl_breach'),
                'updates':r['updates'],'gpu_memory':r['memory']} for r in rows]
    return {'fit':summary,'contract':contract,'step_history':history,
            'in_sample_reward_by_complete_pass':[mean(row['mean_reward'] for row in rows[i:i+groups_per_epoch])
                 for i in range(0,len(rows)-groups_per_epoch+1,groups_per_epoch)],
            'merge_gate':{k:v for k,v in state.items() if k != 'per_tensor'}}


def math_eval(run, fits, admitted):
    bank = {arm:validation_receipt(run/'eval'/arm, 'turn41', arm, cells) for arm in ('base', *admitted)}
    base = bank['base']
    for arm,row in bank.items():
        expected = fits[arm]['merge_gate']['overlay_manifest_sha256'] if arm != 'base' else None
        if row['device'] != base['device'] or row['overlay_manifest_sha256'] != expected:
            raise ValueError('All MATH arms require the same physical GPU/scheduler and exact accepted model')
    effects = {}
    anchor = base['metrics'][f'seed_{PRIMARY}/sample_k12']
    for arm in admitted:
        metrics = bank[arm]['metrics']
        comparisons = {cell:paired(result['correctness'],base['metrics'][cell]['correctness'])
                       for cell,result in metrics.items()}
        for k in (4,8):
            modes = [f'seed_{seed}/sample_k{k}' for seed in (PRIMARY, SECOND)]
            comparisons[f'k{k}_both_seeds_vs_base'] = cluster_seeds(
                [metrics[cell]['correctness'] for cell in modes],
                [base['metrics'][cell]['correctness'] for cell in modes])
            primary = metrics[modes[0]]
            comparisons[f'k{k}_primary_vs_base_k12'] = paired(primary['correctness'],anchor['correctness']) | {
                'same_card_fractional_wall_saving':1-primary['wall_s']/anchor['wall_s']}
        effects[arm] = comparisons
    return bank, effects


def countdown_eval(run, fits, admitted, dev):
    grade = judges()[1]
    bank = {arm:read_countdown_eval(run,arm,dev,grade,{'summary':fits[arm]['fit']} if arm != 'base' else None)
            for arm in ('base', *admitted)}
    fields = ('official_verified_coverage', 'official_plurality_representative_correct', 'certainty_tie_author_verified')
    ids = [q['source_row_id'] for q in dev]
    comparisons = {}
    for arm in admitted:
        comparisons[arm] = {mode:{col:paired_outcomes([q[col] for q in bank[arm]['modes'][mode]['per_question']],
                [q[col] for q in bank['base']['modes'][mode]['per_question']],ids)
                for col in fields} for mode,_,_ in MODES}
    for member in bank.values():
        sentinel = member['contract']['certainty_sentinel']
        equivalent = sentinel['same_token_ids'] == sentinel['tickets']
        member['same_pass_observer_overhead_fraction'] = (
            sentinel['observed_service_s']/sentinel['plain_service_s']-1 if equivalent else None)
    return bank, comparisons


def build(run, task, support_path, dev_path, decode=None):
    support = load_panel(support_path,SUPPORT_SHAS[task],task,'support')
    dev = load_panel(dev_path,DEV_SHAS[task],task,'dev')
    if {q['source_row_id'] for q in support} & {q['source_row_id'] for q in dev}:
        raise ValueError('The isolated support and dev panel identities overlap')
    fits = {arm:summarize_fit(run,task,arm,support,decode) for arm in EVAL_ARMS[task]}
    admitted = [arm for arm,x in fits.items() if x['merge_gate']['status'] == 'COMPLETE']
    bank, effects = math_eval(run,fits,admitted) if task == 'math' else countdown_eval(run,fits,admitted,dev)
    return {'status':'COMPLETE' if len(admitted)==len(fits) else 'COMPLETE_WITH_BLOCKED_ARMS',
            'task':task,'test_used':False,'support_sha256':SUPPORT_SHAS[task],'dev_sha256':DEV_SHAS[task],
            'fits':fits,'arms':bank,'paired_vs_base':effects,
            'scope':'Merged Dev64, same physical GPU within task. Training reward uses the sampled support trajectories.',
            'countdown_training_official_redecode':task=='countdown' and decode is not None}


def render(report):
    lines = [f"# Turn41 {report['task']} Dev64", '', f"Status {report['status']}", '',
             '| Arm | Fit | Optimizer steps | Train GPU-h | Terminal rollout KL | BF16 rounding/update RMS |',
             '|---|---|---:|---:|---:|---:|']
    for arm, entry in report['fits'].items():
        summary = entry['fit']
        gate = entry['merge_gate']
        kl = summary['terminal_batch_policy_kl_nats']
        ratio = gate.get('rounding_to_delta_rms')
        lines.append(f"| {arm} | {gate['status']} | {summary['optimizer_updates']} | "
                     f"{summary['timing']['allocated_gpu_h']:.4f} | {kl if kl is not None else '—'} | "
                     f"{ratio if ratio is not None else '—'} |")
    lines.extend(['','| Arm | Cell | Accuracy | Tokens | Service GPU-s | Preemptions |',
                  '|---|---|---:|---:|---:|---:|'])
    for arm, entry in report['arms'].items():
        for cell,row in entry.get('metrics',entry.get('modes')).items():
            score = row.get('accuracy_pct',row.get('official_verify_first_pct'))
            elapsed = row.get('wall_s',row.get('service_wall_s'))
            lines.append(f"| {arm} | {cell} | {score:.2f}% | {row['generated_tokens']:,} | "
                         f"{elapsed:.2f} | {row['preemptions']} |")
    if report['task'] == 'countdown':
        lines.extend(['','| Arm | K10 certainty tie accuracy | Same-pass sentinel parity | Plain/observed GPU-s |',
                      '|---|---:|---:|---:|'])
        for arm,entry in report['arms'].items():
            s = entry['contract']['certainty_sentinel']
            score = entry['modes']['sample_k10']['certainty_tie_official_pct']
            lines.append(f"| {arm} | {score:.2f}% | {s['same_token_ids']}/{s['tickets']} | "
                         f"{s['plain_service_s']:.2f}/{s['observed_service_s']:.2f} |")
    return '\n'.join(lines)+'\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',choices=EVAL_ARMS,required=True)
    for key in ('run','support','dev'):
        parser.add_argument(f'--{key}',type=Path,required=True)
    parser.add_argument('--tokenizer-model',type=Path)
    args = parser.parse_args()
    decode = None
    if args.task == 'countdown' and args.tokenizer_model is not None:
        from transformers import AutoTokenizer
        if digest(args.tokenizer_model/'tokenizer.json')!=TOKENIZER_SHA:
            raise ValueError('Countdown auditing must use the exact frozen tokenizer')
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_model,local_files_only=True)
        decode = lambda ids:tokenizer.decode(ids,skip_special_tokens=True)
    result = build(args.run,args.task,args.support,args.dev,decode)
    atomic_json(args.run/'audited_summary.json',result)
    path = args.run/'RESULT.md.tmp'
    path.write_text(render(result))
    path.replace(args.run/'RESULT.md')
