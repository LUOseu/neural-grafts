#!/usr/bin/env python3
"""Collect pinned MATH Level-5 support and dev K12 raw native token telemetry."""

import argparse
import fcntl
import importlib.metadata
from pathlib import Path
from time import perf_counter

from formal_discovery import atomic_json, digest, read_json
from level5_locked_native import MODEL_CONFIG_SHA256, SETTINGS, VLLM
from level5_wave_benchmark import Engine, assignments
from native_online_certainty import GPU_UUID, guard_gpu, pair_receipts
from token_telemetry_turn35 import NativeTokenTelemetry

FORMAL_SHA256 = '9e822b01582eccbf8f7e977765148b68fd29973b3ca422f1547d6d6730040303'
PANELS = {
    'support': ('733ca0c554e9e446dd0eb5c9c0e4163e1d717df941309eaacbe4f4637b4319d5', 120),
    'dev': ('bda5613b0630e6fd7f628c74ce886e8d85c21700d58daf2fcee31daf830d806e', 64),
}
K = 12
COHORT = 16
SUPPORT_SEED = SETTINGS['seed'] + 2**20


def load_panels(args):
    panels = {}
    for panel, (sha, count) in PANELS.items():
        source = getattr(args, panel)
        if digest(source) != sha:
            raise ValueError(f'{panel} hash does not match the frozen standalone export')
        export = read_json(source)
        rows = export[panel]
        if set(export) != {panel, 'provenance'} or len(rows) != count or (
                len({r['source_row_id'] for r in rows}) != count or any(r['level'] != 5 for r in rows)):
            raise ValueError(f'{panel} is not the original split in original order')
        panels[panel] = rows
    support, dev = [{r['source_row_id'] for r in panel} for panel in panels.values()]
    if support & dev:
        raise ValueError('Support and dev question IDs overlap')
    return panels


def execute(engine, hook, plan, reference_steps=0):
    torch = hook.torch
    torch.cuda.synchronize()
    begin = perf_counter()
    with hook.record(reference_steps):
        rows, engine_wall_s, _ = engine.run(plan)
    audit = hook.reconstruct(rows)
    torch.cuda.synchronize()
    service_wall_s = perf_counter() - begin
    if [(r['slot'], r['q']) for r in rows] != plan:
        raise ValueError('Telemetry output does not match requested question-slot coordinates')
    for r in rows:
        r.update(source_row_id=engine.questions[r['q']]['source_row_id'],
                 normalized_key=r['answer'], normalized_correct=r['correct'])
    generated = sum(r['tokens'] for r in rows)
    if generated != audit['captured_decode_tokens'] or audit['text_exact_decode_mismatch']:
        raise ValueError('Missing raw samples or divergent detokenization in native archive')
    return {'rows': rows, 'gpu_wall_s': service_wall_s, 'engine_wall_s': engine_wall_s,
            'generated_tokens': generated, 'audit': audit}


def collect_panel(engine, hook, out, panel):
    out.mkdir(parents=True, exist_ok=True)
    names = {r['source_row_id'] for r in engine.questions}
    contract = {'panel': panel, 'source_row_ids': [r['source_row_id'] for r in engine.questions],
                'source_panel_sha256': PANELS[panel][0], 'formal_split_sha256': FORMAL_SHA256,
                'cohort_size': COHORT, 'k': K, 'generation_seed': engine.args.seed}
    atomic_json(out / 'status.json', {'status': 'RUNNING', 'finished_questions': 0, **contract})
    hashes, tokens, service, inference, discard = {}, 0, 0., 0., 0
    for start in range(0, len(engine.questions), COHORT):
        qids = list(range(start, min(start + COHORT, len(engine.questions))))
        path = out / 'receipts' / f'q{start:04}.json'
        plan = assignments(qids, 0, K)
        if not path.exists():
            atomic_json(path, execute(engine, hook, plan) | {'panel': panel, 'qids': qids})
        item = read_json(path)
        if (item['panel'] != panel or item['qids'] != qids
                or [(r['slot'], r['q']) for r in item['rows']] != plan
                or not all(r['source_row_id'] == engine.questions[r['q']]['source_row_id'] for r in item['rows'])):
            raise ValueError(f'Archive resume found unexpected receipt {path}')
        hashes[path.name] = digest(path)
        tokens += item['generated_tokens']
        service += item['gpu_wall_s']
        inference += item['engine_wall_s']
        discard += item['audit']['discarded_async_post_stop_steps']
        atomic_json(out / 'status.json', {'status': 'RUNNING', 'finished_questions': qids[-1]+1,
                                          'generated_tokens': tokens, **contract})
        print(panel, qids[-1]+1, '/', len(names), 'generated', tokens, 'gpu_s', round(service, 2), flush=True)
    atomic_json(out / 'summary.json', {'status': 'COMPLETE', **contract, 'receipt_sha256': hashes,
                 'gpu_wall_s': service, 'gpu_h': service / 3600., 'engine_wall_s': inference,
                 'generated_tokens': tokens, 'discarded_async_post_stop_steps': discard})


def run(args, panels):
    import torch

    guard_gpu(torch)
    if importlib.metadata.version('vllm') != VLLM or digest(args.model / 'config.json') != MODEL_CONFIG_SHA256:
        raise ValueError('Expected pinned Qwen checkpoint, physical GPU3 and vLLM V0 release')
    out = args.out
    config = SETTINGS | {'model': args.model}
    contract_path = out / 'contract.json'
    marker = {'settings': SETTINGS, 'model_config_sha256': MODEL_CONFIG_SHA256,
              'gpu_uuid': GPU_UUID, 'formal_split_sha256': FORMAL_SHA256,
              'panels': {name: {'source_panel_sha256': sha, 'questions': count} for name, (sha, count) in PANELS.items()},
              'k': K, 'cohort': COHORT, 'top_k': 0, 'support_seed': SUPPORT_SEED,
              'code_sha256': {name: digest(Path(__file__).with_name(name)) for name in (
                  'token_telemetry_turn35.py', 'token_telemetry_kernel_turn35.py', 'collect_token_telemetry_turn35.py',
                  'native_online_certainty.py', 'level5_wave_benchmark.py', 'math_pilot_data.py',
                  'math_pilot_legacy_judge.py')}}
    if contract_path.exists() and read_json(contract_path) != marker:
        raise ValueError('Refusing to alter an existing token-telemetry contract')
    atomic_json(contract_path, marker)
    atomic_json(out / 'status.json', {'status': 'LOADING'})
    engine = Engine(argparse.Namespace(**config), panels['support'] + panels['dev'])
    all_prompts = list(engine.prompts)
    atomic_json(out / 'engine.json', engine.metadata | {'setup_wall_s': engine.initialization_wall_s})
    atomic_json(out / 'status.json', {'status': 'SMOKE'})
    if not (out / 'smoke.json').exists():
        engine.args.limit = 128
        warm_plan = assignments(range(2), 0, 2)
        native, _, _ = engine.run(warm_plan)
        smoke = execute(engine, NativeTokenTelemetry(engine, 4), warm_plan, reference_steps=8)
        parity = pair_receipts(native, smoke['rows'])
        atomic_json(out / 'smoke.json', {'parity': parity, 'telemetry': smoke})
        if any(v for key, v in parity.items() if key != 'tickets'):
            raise ValueError('Exact raw telemetry changed original seeded trajectories')
    engine.args.limit = SETTINGS['limit']
    hook = NativeTokenTelemetry(engine, 0)
    _, support_n = PANELS['support']
    for name, prompts, seed in (
        ('support', all_prompts[:support_n], SUPPORT_SEED),
        ('dev', all_prompts[support_n:], SETTINGS['seed']),
    ):
        if (out / name / 'summary.json').exists():
            continue
        engine.questions, engine.prompts, engine.args.seed = panels[name], prompts, seed
        atomic_json(out / 'status.json', {'status': name.upper()})
        collect_panel(engine, hook, out / name, name)
    atomic_json(out / 'summary.json', {'status': 'COMPLETE', 'contract_sha256': digest(contract_path),
                 'gpu_uuid': GPU_UUID, 'panel_summary_sha256': {name: digest(out / name / 'summary.json') for name in panels},
                 'engine_sha256': digest(out / 'engine.json'), 'smoke_sha256': digest(out / 'smoke.json')})
    atomic_json(out / 'status.json', {'status': 'COMPLETE'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('model', 'out', 'support', 'dev'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    args = parser.parse_args()
    panels = load_panels(args)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, panels)


if __name__ == '__main__':
    main()
