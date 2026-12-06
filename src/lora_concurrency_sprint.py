#!/usr/bin/env python3
"""Matched-ticket, non-test Multi-LoRA capacity benchmark on a single GPU."""

import argparse
from collections import Counter
from pathlib import Path
import time

from formal_discovery import atomic_json, digest, read_json
from formal_lora_runtime import LoRARuntime
from formal_lora_serving import MemoryMonitor


def measure(runtime, panel, candidates, questions, width, token_cap, repetition, gpu):
    rows, dispatches = [], []
    with MemoryMonitor(gpu, .2) as memory:
        wall_start = time.time()
        started = time.perf_counter()
        for begin in range(0, len(candidates), width):
            slots = range(begin, min(begin + width, len(candidates)))
            tickets = [(slot, q, candidates[slot]) for slot in slots for q in questions]
            batch = runtime.generate_mixed(panel, tickets, stream=10 + repetition, max_tokens=token_cap)
            if Counter((slot, q) for slot, q, _ in tickets) != Counter((r['member'], r['q']) for r in batch):
                raise RuntimeError('A benchmark batch returned the wrong ballot tickets')
            rows.extend(batch)
            dispatches.append(len(tickets))
        elapsed = time.perf_counter() - started
        wall_end = time.time()
    tokens = sum(row['tokens'] for row in rows)
    return {'panel': panel, 'width': width, 'requests': len(rows), 'dispatch_sizes': dispatches,
            'allocated_one_gpu_s': elapsed, 'generated_tokens': tokens, 'generated_tokens_per_gpu_s': tokens / elapsed,
            'prompt_tokens': sum(row['prompt_tokens'] for row in rows), 'max_tokens': token_cap,
            'repetition': repetition, 'sampled_memory': memory.report(wall_start, wall_end), 'ballots': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Prepared formal LoRA Qwen run on the same host')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--model', help='Override only the local path to the same Qwen checkpoint')
    parser.add_argument('--checkout', help='Override the local path to the same Countdown judge')
    parser.add_argument('--physical-gpu', required=True)
    parser.add_argument('--slots', type=int, required=True)
    parser.add_argument('--max-num-seqs', type=int, required=True)
    parser.add_argument('--max-num-batched-tokens', type=int, default=8192)
    parser.add_argument('--widths', type=int, nargs='+', required=True)
    parser.add_argument('--gpu-util', type=float, default=.80)
    parser.add_argument('--only', choices=('discovery16x16', 'serving8x32'))
    parser.add_argument('--token-cap', type=int, default=192)
    parser.add_argument('--repetitions', type=int, default=2)
    args = parser.parse_args()
    if len(set(args.widths)) != len(args.widths) or not 1 <= min(args.widths) <= max(args.widths) <= min(args.slots, 16):
        parser.error('Widths must be distinct and in the engine adapter range [1, 16]')
    if min(args.max_num_seqs, args.max_num_batched_tokens, args.token_cap, args.repetitions) < 1:
        parser.error('Scheduler settings, generation cap and repetitions must be positive')
    src = args.source
    contract, split = [read_json(src / name) for name in ('contract.json', 'split.json')]
    out = args.out.resolve()
    src_contract = src / 'contract.json'
    model, checkout = args.model or contract['model'], args.checkout or contract['official_checkout']
    if digest(Path(model) / 'config.json') != contract['model_config_sha256']:
        raise ValueError('Mismatched checkpoint configuration')
    if digest(Path(checkout) / 'data_handlers/countdown.py') != contract['handler_sha256']:
        raise ValueError('Mismatched frozen Countdown judge')
    plan = read_json(src / 'plans/s1.json')['candidates'][:16]
    if len(plan) != 16:
        raise ValueError('The benchmark needs its fixed 16 adapter descriptors')
    candidates = [(row['seed'], row['sigma']) for row in plan]
    runtime_config = contract | {'model': model, 'official_checkout': checkout, 'max_loras': args.slots,
                                'max_num_seqs': args.max_num_seqs, 'max_num_batched_tokens': args.max_num_batched_tokens,
                                'gpu_util': args.gpu_util, 'adapter_dir': str(out / 'adapters')}
    run_config = {'source_contract': digest(src_contract), 'source_split': digest(src / 'split.json'),
                  'candidate_ids': [row['id'] for row in plan], 'token_cap': args.token_cap, 'widths': args.widths,
                  'runtime': runtime_config, 'repetitions': args.repetitions, 'only': args.only}
    if (out / 'contract.json').exists() and read_json(out / 'contract.json') != run_config:
        raise ValueError('Use a new output path when changing the benchmark contract')
    atomic_json(out / 'contract.json', run_config)
    atomic_json(out / 'status.json', {'state': 'STARTING_ENGINE'})
    runtime = LoRARuntime(runtime_config, split)
    for descriptor in candidates:
        runtime.adapter_request(descriptor)
    warm = min(args.slots, len(candidates))
    runtime.generate_mixed('support', [(i, i, spec) for i, spec in enumerate(candidates[:warm])], max_tokens=12)
    arms = {'discovery16x16': ('support', candidates, range(16)), 'serving8x32': ('dev', candidates[:8], range(32))}
    if args.only:
        arms = {args.only: arms[args.only]}
    result = {'setup_s_excludes_adapter_export_and_warmup': runtime.setup_s, 'vllm': runtime.vllm_version, 'arms': {}}
    for repetition in range(args.repetitions):
        widths = args.widths if repetition % 2 == 0 else list(reversed(args.widths))
        for name, (panel, descriptors, questions) in arms.items():
            for width in widths:
                if width > len(descriptors):
                    continue
                key = f'{name}_w{width}_r{repetition}'
                path = out / f'{key}.json'
                atomic_json(out / 'status.json', {'state': 'RUNNING', 'current': key})
                if not path.exists():
                    atomic_json(path, measure(runtime, panel, descriptors, questions, width, args.token_cap, repetition, args.physical_gpu))
                record = read_json(path)
                result['arms'][key] = {k: v for k, v in record.items() if k != 'ballots'}
                print(key, f'{record["generated_tokens_per_gpu_s"]:.1f} tok/GPU-s', flush=True)
                atomic_json(out / 'summary.json', result)
    atomic_json(out / 'base_probe.json', runtime.verify_base())
    atomic_json(out / 'status.json', {'state': 'COMPLETE'})


if __name__ == '__main__':
    main()
