#!/usr/bin/env python3
"""Locked-test same-A6000 quality/cost frontier with a dev-frozen wave schedule."""

import argparse
from dataclasses import replace
from pathlib import Path
import time

from formal_discovery import Runtime, atomic_json, digest, read_json
from formal_lora_runtime import LoRARuntime
from formal_lora_serving import MemoryMonitor, evaluate_mixed
from formal_serving import Arm, build_arms, compare, evaluate

SCHEDULES = ((32, (4, 2, 2, 2), False), (32, (6, 4), False), (32, (6, 2, 2), False), (32, (8, 2), False),
             (48, (4, 2, 2, 2), False), (48, (6, 4), False), (64, (4, 2, 2, 2), False),
             (32, (6, 4), True), (48, (6, 4), True))
EXPERTS = ('tandem10_uniform_exact', 'tandem10_softmax_exact')


def measure(runtime, panel, arm, ingress, gpu, schedule=None, adaptive=False):
    with MemoryMonitor(gpu, .25) as monitor:
        begin = time.time()
        if schedule:
            row = evaluate_mixed(runtime, panel, replace(arm, block=max(schedule)), ingress, stream=32,
                                 wave_sizes=schedule, adaptive_tail=adaptive)
        else:
            row = evaluate(runtime, panel, arm, ingress, stream=2)
        end = time.time()
    row['peak_memory'] = monitor.report(row.get('start_unix_s', begin), row.get('end_unix_s', end))
    return row


def resumable(path, fn):
    if not path.is_file():
        atomic_json(path, fn())
    return read_json(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('base', 'lora'))
    parser.add_argument('--dense', type=Path, required=True)
    parser.add_argument('--lora-source', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--physical-gpu', required=True)
    args = parser.parse_args()
    source, out, gpu = args.dense, args.out, args.physical_gpu
    split = read_json(source / 'split.json')
    original = read_json(source / 'contract.json')
    original_settings = read_json(source / 'serving/settings.json')
    calibration = read_json(source / 'serving/calibration.json')
    if digest(source / 'split.json') != original_settings['split_sha256']:
        raise ValueError('Dense settings and frozen split disagree')
    gpu_id = gpu
    receipt = out / 'device.json'
    binding = {'gpu_uuid': gpu_id, 'split_sha256': digest(source / 'split.json'), 'base_temperature': calibration['50']['selected_temperature']}
    if receipt.is_file() and read_json(receipt) != binding:
        raise ValueError('This frontier requires the same physical GPU and split for both backends')
    atomic_json(receipt, binding)
    if args.mode == 'base':
        config = original | {key: original_settings[key] for key in ('gpu_util', 'max_num_seqs', 'max_num_batched_tokens')}
        path = out / 'base_k50.json'
        if not path.is_file():
            atomic_json(out / 'status.json', {'state': 'BASE_K50'})
            runtime = Runtime(config, split)
            base = Arm('base_k50_batched', (None,) * 50, (1,) * 50, tuple(range(50)), calibration['50']['selected_temperature'], 0)
            timings = []
            for ingress in (16, 32, 48):
                row = resumable(out / 'base_dev' / f'{ingress}.json', lambda: measure(runtime, 'dev', base, ingress, gpu))
                timings.append((ingress, row['allocated_one_gpu_s'], row['accuracy_pct']))
            best_accuracy = max(row[2] for row in timings)
            best = min((row for row in timings if row[2] >= best_accuracy - 1.), key=lambda row: row[1])
            atomic_json(out / 'base_dev_selection.json', {'ingress': best[0], 'dev_grid': timings,
                                                         'dev_gpu_s': sum(row[1] for row in timings)})
            atomic_json(path, measure(runtime, 'test', base, best[0], gpu))
        atomic_json(out / 'status.json', {'state': 'WAITING_FOR_LORA_DISCOVERY'})
        return
    src = args.lora_source
    if src is None or not (out / 'base_k50.json').is_file():
        parser.error('LoRA phase requires both the source discovery run and the same-device baseline receipt')
    if read_json(src / 'split.json') != split:
        raise ValueError('LoRA and dense experiments use different support/dev/test questions')
    contract = read_json(src / 'contract.json')
    local_model, local_judge = original['model'], original['official_checkout']
    if (digest(Path(local_model) / 'config.json') != contract['model_config_sha256'] or
            digest(Path(local_judge) / 'data_handlers/countdown.py') != contract['handler_sha256']):
        raise ValueError('LoRA source model/judge differs from the A6000 local files')
    discovery = read_json(src / 'discovery.json')
    source_identity = out / 'lora_contract.json'
    lora_settings = {'discovery_sha256': digest(src / 'discovery.json'), 'source_contract_sha256': digest(src / 'contract.json'),
                     'program_sha256': digest(__file__), 'wave_schedules': jsonable_schedules(),
                     'max_loras': 8, 'max_num_seqs': 256, 'max_num_batched_tokens': 16384, 'gpu_util': .82}
    if source_identity.is_file() and read_json(source_identity) != lora_settings:
        raise ValueError('Existing measurements have different LoRA settings')
    atomic_json(source_identity, lora_settings)
    engine_settings = {key: lora_settings[key] for key in ('max_loras', 'max_num_seqs', 'max_num_batched_tokens', 'gpu_util')}
    runtime = LoRARuntime(contract | engine_settings | {'model': local_model, 'official_checkout': local_judge,
                                                        'adapter_dir': str(out / 'adapters')}, split)
    arms = build_arms(discovery, {int(k): v for k, v in calibration.items()}, 4)
    for name in EXPERTS:
        for voter in arms[name].voters:
            runtime.adapter_request(voter)
    tuned, offline = {}, 0.
    for name in EXPERTS:
        candidates = []
        for ingress, widths, adaptive in SCHEDULES:
            key = str(ingress) + '_' + '_'.join(map(str, widths)) + ('_adaptive' if adaptive else '')
            path = out / 'dev' / name / f'{key}.json'
            atomic_json(out / 'status.json', {'state': 'DEV', 'arm': name, 'schedule': key})
            row = resumable(path, lambda: measure(runtime, 'dev', arms[name], ingress, gpu, widths, adaptive))
            audit = row['vote_identity']
            if not audit['checked'] or audit['flips']:
                raise RuntimeError('Dev exact-vote assertion failed')
            offline += row['allocated_one_gpu_s'] + audit['audit_seconds']
            candidates.append((row['accuracy_pct'], row['allocated_one_gpu_s'], ingress, widths, adaptive))
        best = max(item[0] for item in candidates)
        _, _, ingress, widths, adaptive = min((item for item in candidates if item[0] >= best - 1.), key=lambda item: item[1])
        tuned[name] = {'ingress': ingress, 'waves': list(widths), 'adaptive_tail': adaptive}
    selection = out / 'locked_selection.json'
    if selection.is_file() and read_json(selection) != tuned:
        raise ValueError('Frozen test schedules changed')
    atomic_json(selection, tuned)
    base = read_json(out / 'base_k50.json')
    base_offline = calibration['50']['allocated_gpu_s'] + read_json(out / 'base_dev_selection.json')['dev_gpu_s']
    result = {'base': stats(base), 'arms': {}, 'paired': {}, 'selection': tuned, 'dev_gpu_s': offline,
              'GPU': gpu_id, 'engine': runtime.vllm_version}
    for name, plan in tuned.items():
        atomic_json(out / 'status.json', {'state': 'TEST', 'arm': name})
        row = resumable(out / 'test' / f'{name}.json', lambda: measure(runtime, 'test', arms[name], plan['ingress'], gpu, plan['waves'], plan['adaptive_tail']))
        if not row['vote_identity']['checked'] or row['vote_identity']['flips']:
            raise RuntimeError('Test exact-vote assertion failed')
        result['arms'][name] = stats(row)
        result['paired'][name] = compare('base_k50_batched', base, base_offline,
                                        name, row, discovery['primary']['allocated_gpu_s'] + offline, 1.)
        atomic_json(out / 'summary.json', result)
    atomic_json(out / 'base_probe.json', runtime.verify_base())
    atomic_json(out / 'status.json', {'state': 'COMPLETE'})


def jsonable_schedules():
    return [[ingress, list(widths), adaptive] for ingress, widths, adaptive in SCHEDULES]


def stats(row):
    fields = ('accuracy_pct', 'allocated_one_gpu_s', 'generated_tokens', 'latency_p50_s', 'latency_p95_s', 'mean_calls', 'peak_memory')
    return {key: row[key] for key in fields} | {'first_wave_stop_count': row.get('first_wave_stop_count'),
                                             'audit_flips': row['vote_identity']['flips']}


if __name__ == '__main__':
    main()
