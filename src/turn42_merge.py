#!/usr/bin/env python3
"""Verify a Turn42 completed fit and seal its exact BF16 overlay with RMS diagnostics."""

import argparse
import math
from pathlib import Path

from formal_discovery import atomic_json, read_json
from turn39_checkpoint_merge import file_sha256, staged_overlay
from turn40_checkpoint_merge import adapter_plan
from turn40_data import load_panel
from turn40_math_audit import schedule_indices
from turn41_merge import FIT_BATCH_QUESTIONS, FIT_STEPS, SUPPORT_SHAS, merge_gate, verified_fit


MIDPOINT = {task:steps//2 for task,steps in FIT_STEPS.items()}
ARMS = ('last2','last4','full')
MID_FILES = {'peft/README.md','peft/adapter_config.json','peft/adapter_model.safetensors','training_state.pt'}


def verify_midpoint(fit, summary, contract, task):
    designation = MIDPOINT[task]
    half = summary.get('mid_checkpoint')
    if contract['mid_checkpoint_step'] != designation:
        raise ValueError('Requested halfway checkpoint changed the frozen step')
    relative = Path('checkpoints')/f'step_{designation:03d}'
    directory = fit/relative
    if half is None:
        if summary['rollout_steps'] >= designation and (
                summary['status']=='COMPLETE' or summary['rollout_steps']>designation):
            raise ValueError('Missing required sealed halfway training checkpoint')
        return None
    manifest = directory/'manifest.json'
    outcome = read_json(manifest)
    if (half['path'] != str(relative) or half['step'] != designation
            or summary['rollout_steps'] < designation or file_sha256(manifest) != half['manifest_sha256']
            or outcome['step'] != designation or outcome['contract_sha256'] != summary['contract_sha256']
            or outcome['step_receipt_sha256'] != summary['receipt_sha256'][f'step_{designation:03d}.json']
            or set(outcome['files_sha256']) != MID_FILES
            or not math.isfinite(half['allocated_gpu_s']) or half['allocated_gpu_s'] <= 0):
        raise ValueError('Turn42 halfway checkpoint identity or file inventory changed')
    for name, want in outcome['files_sha256'].items():
        if file_sha256(directory/name) != want:
            raise ValueError(f'Turn42 halfway checkpoint data changed: {name}')
    return half | {'files_sha256':outcome['files_sha256'], 'role':'midpoint_only'}


def terminal_fit(fit, task, arm, support_path):
    provenance, summary, adapter = verified_fit(fit, task, arm, False)
    cpath = fit/'contract.json'
    contract = read_json(cpath)
    if (summary['status'] not in ('COMPLETE','EARLY_STOP_KL_LIMIT')
            or file_sha256(cpath) != summary['contract_sha256']
            or contract['lr'] != (.0001 if arm=='full' else .0003)):
        raise ValueError('Expected the immutable formal Turn42 optimizer recipe or recorded KL stop')
    if adapter is None and (summary['checkpoint'] is not None or summary['checkpoint_sha256']):
        raise ValueError('A KL-stopped run cannot promote its midpoint as a terminal adapter')
    support = load_panel(support_path,SUPPORT_SHAS[task],task,'support')
    if (contract['steps'] != FIT_STEPS[task] or contract['support_per_step'] != FIT_BATCH_QUESTIONS[task]
            or contract['seed'] != 40126 or not 0 < summary['rollout_steps'] <= contract['steps']):
        raise ValueError('Invalid frozen support schedule')
    ids = [row['source_row_id'] for row in support]
    schedule = schedule_indices(len(ids),contract['steps'],contract['support_per_step'],contract['seed'])
    verified_count = 0
    for i, coordinates in enumerate(schedule[:summary['rollout_steps']],1):
        label = f'step_{i:03d}.json'
        source = fit/label
        row = read_json(source)
        if (file_sha256(source) != summary['receipt_sha256'][label] or row['step'] != i
                or row['questions'] != [ids[j] for j in coordinates]
                or row['old_live_values_checked'] != row['completion_tokens']
                or len(row['rewards']) != 8*len(coordinates)):
            raise ValueError(f'Invalid on-policy support visitation or grouped behavior at {source}')
        verified_count += len(coordinates)
    mid = verify_midpoint(fit,summary,contract,task)
    return provenance | {'role':'terminal_only','verified_support_visits':verified_count,'midpoint':mid}, summary, adapter


def run(base, fit, out, task, arm, support=None):
    gate_path = fit/'merge_gate.json'
    source, summary, adapter = terminal_fit(fit,task,arm,support)
    if adapter is None:
        atomic_json(gate_path,source | {'status':'BLOCKED_TRAINING','fit_status':summary['status']})
        return 4
    proof = staged_overlay(base,adapter,out,arm,plan_builder=adapter_plan)
    report = merge_gate(proof['targets'])
    passed = report['status']=='COMPLETE'
    atomic_json(gate_path,source | report | {
        'status':'COMPLETE','rounding_rule':'reporting_only','rounding_target_met':passed,
        'overlay_published':True,'overlay_manifest_sha256':file_sha256(out/'overlay_manifest.json'),
        'generation_cpu_wall_s':proof['generation_cpu_wall_s']})
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('base','fit','out','support'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--task',choices=FIT_STEPS,required=True)
    parser.add_argument('--arm',choices=ARMS,required=True)
    args = parser.parse_args()
    raise SystemExit(run(args.base,args.fit,args.out,args.task,args.arm,args.support))
