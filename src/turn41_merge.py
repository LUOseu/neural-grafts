#!/usr/bin/env python3
"""Gate a physical Turn41 BF16 merge using exact scoped, element-weighted RMS norms."""

import argparse
from collections import defaultdict
import math
from pathlib import Path
import re

from formal_discovery import atomic_json, read_json
from turn39_checkpoint_merge import file_sha256, staged_overlay
from turn40_checkpoint_merge import TARGETS, adapter_plan
from turn40_data import COUNTDOWN_SUPPORT_SHA
from turn37_data import MODEL_SHA, SUPPORT_SHA as MATH_SUPPORT_SHA


MAX_ROUNDING_RATIO = .20
MAX_POLICY_KL = .15
SUPPORT_SHAS = {'math': MATH_SUPPORT_SHA, 'countdown': COUNTDOWN_SUPPORT_SHA}
FIT_STEPS = {'math': 30, 'countdown': 24}
FIT_BATCH_QUESTIONS = {'math': 8, 'countdown': 5}
TOKEN_CAPS = {'math': 2048, 'countdown': 1024}
EVAL_ARMS = {'math': ('last4', 'full'), 'countdown': ('last2', 'last4', 'full')}
TARGET_KEY = re.compile(r'^model\.layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)\.weight$')


class MergeRejected(Exception):
    pass


def norms(rows):
    count = sum(row['elements'] for row in rows)
    delta_sq = math.fsum(row['elements'] * row['fp32_delta_rms']**2 for row in rows)
    round_sq = math.fsum(row['elements'] * row['rmse_bf16_rounding']**2 for row in rows)
    if not count or not math.isfinite(delta_sq) or not math.isfinite(round_sq):
        raise ValueError('Empty or nonfinite BF16 projection audit')
    return {'elements': count, 'changed_elements': sum(row['changed_elements'] for row in rows),
            'ideal_fp32_delta_rms': math.sqrt(delta_sq / count),
            'bf16_rounding_rms': math.sqrt(round_sq / count),
            'rounding_to_delta_rms': math.sqrt(round_sq / delta_sq) if delta_sq else None}


def merge_gate(targets):
    by_layer = defaultdict(list)
    by_projection = defaultdict(list)
    for key, row in targets.items():
        match = TARGET_KEY.fullmatch(key)
        if not match or match[2] not in TARGETS or not 0 <= row['changed_elements'] <= row['elements']:
            raise ValueError(f'Invalid scoped RMS projection at {key}')
        by_layer[match[1]].append(row)
        by_projection[match[2]].append(row)
    overall = norms(list(targets.values()))
    ratio = overall['rounding_to_delta_rms']
    return overall | {
        'status': 'COMPLETE' if ratio is not None and ratio < MAX_ROUNDING_RATIO else 'BLOCKED_BF16_ROUNDING',
        'strict_upper_bound': MAX_ROUNDING_RATIO,
        'projection_count': len(targets),
        'by_layer': {k: norms(v) for k, v in sorted(by_layer.items(), key=lambda x: int(x[0]))},
        'by_projection': {k: norms(v) for k, v in sorted(by_projection.items())},
        'per_tensor': targets,
        'interpretation': 'Weight-space error norm divided by ideal update norm. Functional agreement requires independent output comparison.',
    }


def verified_fit(fit, task, arm, smoke):
    path = fit / 'summary.json'
    summary = read_json(path)
    provenance = {'fit_summary_sha256': file_sha256(path), 'task': task, 'arm': arm, 'smoke': smoke}
    if summary['status'] != 'COMPLETE':
        return provenance, summary, None
    cpath = fit / 'contract.json'
    c = read_json(cpath)
    steps = 2 if smoke else FIT_STEPS[task]
    per_step = c['support_per_step'] if smoke else FIT_BATCH_QUESTIONS[task]
    expected = {'task': task, 'arm': arm, 'rank': 16, 'alpha': 32, 'group_size': 8, 'steps': steps,
                'support_per_step': per_step, 'cap_new_tokens': TOKEN_CAPS[task], 'cap_reward_zero': True,
                'support_count': 120, 'support_manifest_sha256': SUPPORT_SHAS[task], 'temperature': .8,
                'kl_beta': .02, 'micro_reuse_updates': 4, 'max_policy_kl_nats': MAX_POLICY_KL,
                'model_config_sha256': MODEL_SHA, 'top_p': 1., 'top_k': 0, 'rollout_backend': 'live'}
    if (any(c[k] != v for k,v in expected.items()) or set(c['target_modules']) != TARGETS
            or c['lr'] not in ((.0001, .0003) if arm == 'full' else (.0003,))
            or (not smoke and (c['support_exposure'] != 120 or c['named_smoke_questions'] or c['seed'] != 40126))
            or summary['contract_sha256'] != file_sha256(cpath)
            or (summary['rollout_steps'], summary['optimizer_updates'], summary['rollouts']) != (steps, steps*4, steps*per_step*8)
            or not 0 <= summary['peak_policy_kl_nats'] <= MAX_POLICY_KL
            or not 0 <= summary['terminal_batch_policy_kl_nats'] <= MAX_POLICY_KL):
        raise ValueError('Turn41 fit contract, exposure, updates, or KL limit mismatch')
    for i in range(1, steps+1):
        name = f'step_{i:03d}.json'
        source = fit / name
        if summary['receipt_sha256'][name] != file_sha256(source):
            raise ValueError(f'Step receipt changed: {source}')
        step = read_json(source)
        if (step['step'] != i or step.get('kl_breach') or not 0 <= step['post_update_kl_nats'] <= MAX_POLICY_KL
                or [x['inner_update'] for x in step['updates']] != [1, 2, 3, 4]):
            raise ValueError(f'Invalid Turn41 completed optimizer round: {source}')
    adapter = fit / 'checkpoints/peft'
    for name, want in summary['checkpoint_sha256'].items():
        if file_sha256(fit / name) != want:
            raise ValueError(f'Saved PEFT checkpoint changed: {name}')
    tensor_sha = file_sha256(adapter / 'adapter_model.safetensors')
    config_sha = file_sha256(adapter / 'adapter_config.json')
    if any(summary['checkpoint_sha256'].get(str((adapter/name).relative_to(fit))) != sha
           for name,sha in [('adapter_config.json',config_sha), ('adapter_model.safetensors',tensor_sha)]):
        raise ValueError('Terminal adapter is missing from the checkpoint hash inventory')
    return provenance | {'fit_contract_sha256': file_sha256(cpath), 'adapter_tensor_sha256': tensor_sha,
                         'adapter_config_sha256': config_sha}, summary, adapter


def run(base, fit, out, task, arm, smoke=False):
    if not smoke and out is None:
        raise ValueError('A formal merge requires its sealed output directory')
    gate_path = fit / 'merge_gate.json'
    provenance, summary, adapter = verified_fit(fit, task, arm, smoke)
    if adapter is None:
        atomic_json(gate_path, provenance | {'status': 'BLOCKED_TRAINING', 'fit_status': summary['status']})
        return 4

    def authorize(targets):
        decision = merge_gate(targets)
        if decision['status'] != 'COMPLETE':
            atomic_json(gate_path, provenance | decision)
            raise MergeRejected

    try:
        proof = staged_overlay(base, adapter, None if smoke else out, arm, plan_builder=adapter_plan,
                               publication_guard=None if smoke else authorize)
    except MergeRejected:
        return 3
    decision = merge_gate(proof['targets'])
    if not smoke:
        decision['overlay_manifest_sha256'] = file_sha256(out/'overlay_manifest.json')
    atomic_json(gate_path, provenance | decision | {'overlay_published': not smoke,
                'generation_cpu_wall_s': proof['generation_cpu_wall_s']})
    return 0 if decision['status'] == 'COMPLETE' else 3


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--fit',type=Path,required=True)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--task',choices=EVAL_ARMS,required=True)
    parser.add_argument('--arm',choices=('last2','last4','full'),required=True)
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    if not args.smoke and (args.out is None or args.arm not in EVAL_ARMS[args.task]):
        parser.error('A scheduled formal arm and output are required to publish a merge')
    raise SystemExit(run(args.base,args.fit,args.out,args.task,args.arm,args.smoke))
