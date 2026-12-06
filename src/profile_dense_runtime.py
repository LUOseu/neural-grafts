#!/usr/bin/env python3
"""Profile dense execution boundaries in a separate run on a free A6000."""

import argparse
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
import time
from unittest.mock import patch

from formal_discovery import Runtime, atomic_json, digest, read_json
from formal_serving import build_arms, evaluate


@contextmanager
def profile_calls(runtime, clock=time.perf_counter):
    seconds, calls = Counter(), Counter()
    names = {'perturb_self_weights': 'perturb_rpc', 'ts_restore_base': 'restore_rpc'}
    original_rpc, original_generate = runtime.rpc, runtime.engine.generate

    def timed(label, func, *args, **kwargs):
        started = clock()
        try:
            return func(*args, **kwargs)
        finally:
            seconds[label] += clock() - started
            calls[label] += 1

    def rpc(method, *args):
        return timed(names[method], original_rpc, method, *args) if method in names else original_rpc(method, *args)

    def generate(*args, **kwargs):
        return timed('engine_generate', original_generate, *args, **kwargs)

    with patch.object(runtime, 'rpc', rpc), patch.object(runtime.engine, 'generate', generate):
        yield {'seconds': seconds, 'calls': calls}


def run(args):
    source = args.source
    split_path = source / 'split.json'
    contract, split = read_json(source / 'contract.json'), read_json(split_path)
    serving = read_json(source / 'serving/settings.json')
    if digest(split_path) != serving['split_sha256']:
        raise ValueError('The serving contract and frozen split disagree')
    calibration = {int(k): v for k, v in read_json(source / 'serving/calibration.json').items()}
    arms = build_arms(read_json(source / 'discovery.json'), calibration, serving['base_exact_chunk'])
    gpu_settings = ('gpu_util', 'max_num_seqs', 'max_num_batched_tokens')
    records = []
    started = time.perf_counter()
    runtime = Runtime(contract, split)
    discovery_setup = time.perf_counter() - started
    for stage in ('s1', 's2', 's3', 'random'):
        plan = read_json(source / 'plans' / f'{stage}.json')
        left, right = plan['q_range']
        selected = plan['candidates'][:args.discovery_batches]
        started = time.perf_counter()
        tokens = 0
        with profile_calls(runtime) as report:
            for candidate in selected:
                rows = runtime.generate('support', [(0, q) for q in range(left, right)],
                                        perturbation=(candidate['seed'], candidate['sigma']))
                tokens += sum(row['tokens'] for row in rows)
        allocated = time.perf_counter() - started
        records.append({'stage': stage, 'candidates': [c['id'] for c in selected], 'questions_per_batch': right - left,
                        'generated_tokens': tokens, 'allocated_gpu_s': allocated,
                        'residual_host_s': allocated - sum(report['seconds'].values()), 'components': report})
    serving_setup = 0.0
    if any(contract[key] != serving[key] for key in gpu_settings):
        del runtime
        started = time.perf_counter()
        runtime = Runtime(contract | {key: serving[key] for key in gpu_settings}, split)
        serving_setup = time.perf_counter() - started
    result = {'status': 'COMPLETE', 'scope': 'new host-observed profile; discovery samples; serving audit excluded',
              'source': str(source), 'split_sha256': digest(split_path), 'discovery_setup_s': discovery_setup,
              'discovery': records, 'serving_setup_s': serving_setup, 'serving': []}
    for name in ('base_k10_batched', 'base_k50_batched', 'tandem10_uniform_exact', 'tandem10_softmax_exact'):
        with profile_calls(runtime) as report:
            row = evaluate(runtime, 'test', arms[name], serving['ingress_batch'], stream=2,
                           question_count=args.questions)
        allocated = row['allocated_one_gpu_s']
        result['serving'].append({'arm': name, 'questions': len(row['questions']),
                                  'allocated_gpu_s': allocated, 'generated_tokens': row['generated_tokens'],
                                  'residual_host_s': allocated - sum(report['seconds'].values()), 'components': report})
    atomic_json(args.out, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path, help='Original dense run directory on A6000')
    parser.add_argument('--out', required=True, type=Path, help='Separate profiling JSON destination')
    parser.add_argument('--questions', type=int, default=32, help='Profile the first N locked requests')
    parser.add_argument('--discovery-batches', type=int, default=4, help='Number of archived candidate batches per stage')
    args = parser.parse_args()
    if not 1 <= args.questions <= 256 or args.discovery_batches < 1:
        parser.error('Expected 1–256 questions and at least one discovery batch')
    run(args)


if __name__ == '__main__':
    main()
