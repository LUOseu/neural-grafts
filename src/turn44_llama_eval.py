#!/usr/bin/env python3
"""Matched Llama-only Dev64 evaluation with native vLLM and same-pass Triton certainty."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from importlib.metadata import version
import math
import os
from pathlib import Path
import subprocess
from time import perf_counter
from types import SimpleNamespace

from blackbox_factorial import paired
from formal_discovery import atomic_json, digest, read_json
from math_pilot_data import grade, symbolic_module
from turn37_data import DEV_SHA
from turn37_deveval import LIMIT, TEMPERATURE, TOP_P
from turn38_zero_preempt_audit import score
from turn38_zero_preempt_eval import UUIDS, repeats, safe_window
from turn39_checkpoint_merge import native_checkpoint_overlay
from turn39_merged_eval import PRIMARY, seed_book
from turn40_data import load_panel


MODEL = Path('/data1/dhz/Model/Meta-Llama-3.1-8B-Instruct')
MODEL_HASHES = {
    'config.json': '29e4c210b0d6ac178b16b2a255a568bdb23b581e50ca1ef6a6d071dd85704e6e',
    'tokenizer.json': '79e3e522635f3171300913bb421464a87de6222182a0570b9b2ccba2a964b2b4',
    'tokenizer_config.json': '177c7b61e616fecb84c17ce0591acb92c6c4d60e9ac5ababfb940ff23bbcd424',
    'generation_config.json': '189fb0c0d7fd8a527db217c0a60a0e013f0394cd8800f9697a666a9e75e5f7fd',
    'model.safetensors.index.json': '146776fce3f6db1103aa6f249e65ee5544c5923ce6f971b092eee79aa6e5d37b',
}
GPU = 3
VOCAB = 128256
MODES = (('greedy_k1', 1, True), ('sample_k4', 4, False),
         ('sample_k8', 8, False), ('sample_k12', 12, False))


def ticket_grid(questions, votes):
    return seed_book(questions, votes, PRIMARY)


def certainty_tie_correct(rows):
    counts = Counter(row['answer'] for row in rows if row['answer'])
    if not counts:
        return False
    best_count = max(counts.values())
    by_answer = defaultdict(list)
    for row in rows:
        value = row['pre_boxed_self_certainty']
        if row['answer'] and value is not None:
            if not math.isfinite(value):
                raise ValueError('Nonfinite same-pass certainty')
            by_answer[row['answer']].append(value)

    def tie_key(answer):
        values = by_answer[answer]
        return sum(values) / len(values) if values else -math.inf

    winner = max((answer for answer in counts if counts[answer] == best_count), key=tie_key)
    return any(row['answer'] == winner and row['correct'] for row in rows)


def check_model(base, model):
    if base.resolve(strict=True) != MODEL.resolve(strict=True):
        raise ValueError('Expected the prior pinned official Llama 3.1 8B Instruct checkpoint')
    if any(digest(base / filename) != sha for filename, sha in MODEL_HASHES.items()):
        raise ValueError('Native Llama checkpoint or tokenizer hashes changed')
    if model == base:
        return None
    manifest = model / 'overlay_manifest.json'
    proof = read_json(manifest)
    wanted = proof['inputs']['layers']
    if (Path(proof['inputs']['base']).resolve() != base.resolve() or len(wanted) != 8
            or len(set(wanted)) != 8 or len(proof['targets']) != 56):
        raise ValueError('The treatment must be the sealed eight-layer Llama checkpoint')
    return digest(manifest)


def read_summaries(out):
    summaries = {arm: read_json(out / arm / 'summary.json') for arm in ('base', 'top8')}
    contracts = {arm: read_json(out / arm / 'contract.json') for arm in summaries}
    checks = ('device', 'dev_sha256', 'seed', 'modes', 'prompt_ids_sha256')
    if (any(contracts['base'][field] != contracts['top8'][field] for field in checks)
            or contracts['base']['overlay_manifest_sha256'] is not None
            or not contracts['top8']['overlay_manifest_sha256']):
        raise ValueError('The estimate requires the exact same Llama prompt, device, and native engine')
    for arm, summary in summaries.items():
        if (summary['contract_sha256'] != digest(out / arm / 'contract.json')
                or summary['status'] != 'COMPLETE'
                or contracts[arm]['test_used']
                or contracts[arm]['dev_sha256'] != DEV_SHA):
            raise ValueError('Impure or incomplete Llama evaluation receipt')
        for name, k, _ in MODES:
            receipt_path = out / arm / f'{name}.json'
            receipt = read_json(receipt_path)
            coordinates = [(row['q'], row['slot'], row['seed']) for row in receipt['rows']]
            if (summary['modes'][name]['receipt_sha256'] != digest(receipt_path)
                    or coordinates != ticket_grid(64, k) or receipt['preemptions'] != 0
                    or receipt['certainty_count'] != receipt['generated_tokens']):
                raise ValueError('Llama evaluation differs from the frozen zero-preemption ballot')
    scores = {arm: summary['modes'] for arm, summary in summaries.items()}
    ref, tr = scores['base'], scores['top8']
    effects = {name: paired(tr[name]['correctness'], ref[name]['correctness']) | {
        'same_card_wall_saving': 1 - tr[name]['wall_s'] / ref[name]['wall_s'],
    } for name, _, _ in MODES}
    return {'status': 'COMPLETE', 'test_used': False, 'arms': summaries, 'dev_sha256': DEV_SHA,
            'device': contracts['base']['device'], 'same_k': effects,
            'top8_k8_vs_base_k12': paired(tr['sample_k8']['correctness'], ref['sample_k12']['correctness']) | {
                'same_card_wall_saving': 1 - tr['sample_k8']['wall_s'] / ref['sample_k12']['wall_s'],
            }}


def evaluate(args):
    os.environ['VLLM_USE_V1'] = '0'
    import torch
    from native_online_certainty import NativeCertainty
    from native_online_certainty_kernel import read_full_vocabulary
    from vllm import LLM, SamplingParams

    physical = str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')
    if (os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPU) or torch.cuda.device_count() != 1
            or f'GPU-{physical}' != UUIDS[GPU] or version('vllm') != '0.8.5.post1'):
        raise ValueError('Requires the native stock engine on the pinned single GPU3')
    seen, used = subprocess.check_output(['nvidia-smi', '-i', str(GPU),
        '--query-gpu=uuid,memory.used', '--format=csv,noheader,nounits'], text=True).strip().split(',')
    if seen.strip() != UUIDS[GPU] or int(used) >= 500:
        raise ValueError('Pinned physical GPU does not have an exclusive idle lease')
    overlay_sha = check_model(args.base, args.model)
    if (args.arm == 'base') != (overlay_sha is None):
        raise ValueError('Base needs the original checkpoint, treatment its sealed overlay')
    questions = load_panel(args.dev, DEV_SHA, 'math', 'dev')
    symbolic_module()
    args.out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    with native_checkpoint_overlay(args.model) if overlay_sha else nullcontext():
        engine = LLM(model=str(args.model), dtype='bfloat16', tensor_parallel_size=1,
                     max_model_len=4096, max_num_seqs=64, max_num_batched_tokens=8192,
                     gpu_memory_utilization=.90, enable_prefix_caching=True, enable_chunked_prefill=True,
                     num_scheduler_steps=1, disable_log_stats=True, trust_remote_code=False, enable_lora=False)
    tokenizer = engine.get_tokenizer()
    prompts = [tokenizer.apply_chat_template(row['messages'], tokenize=True, add_generation_prompt=True)
               for row in questions]
    scheduler, = engine.llm_engine.scheduler
    cfg = engine.llm_engine.cache_config
    cap = safe_window(cfg.num_gpu_blocks, cfg.block_size, max(map(len, prompts)), LIMIT, 64)
    scheduler.scheduler_config.max_num_seqs = cap
    observer = NativeCertainty(SimpleNamespace(engine=engine), torch, read_full_vocabulary)
    torch.cuda.synchronize()
    setup = perf_counter() - start

    def decode(wanted, greedy, limit, capture, reference_steps=0):
        if engine.reset_prefix_cache() is not True:
            raise ValueError('vLLM prefix reset failed before an independent ballot')
        parameters = [SamplingParams(n=1, temperature=0. if greedy else TEMPERATURE,
                                     top_p=1. if greedy else TOP_P, max_tokens=limit, seed=seed)
                      for _, _, seed in wanted]
        requests = [{'prompt_token_ids': prompts[q]} for q, _, _ in wanted]
        before = scheduler.num_cumulative_preemption
        torch.cuda.synchronize()
        started = perf_counter()
        with observer.record(reference_steps) if capture else nullcontext():
            results = engine.generate(requests, parameters, use_tqdm=False)
        torch.cuda.synchronize()
        generation = perf_counter() - started
        if scheduler.num_cumulative_preemption != before or len(results) != len(wanted):
            raise ValueError('A native scored or sentinel mode violated the zero-preemption contract')
        rows = []
        for (q, slot, seed), reply in zip(wanted, results):
            if len(reply.outputs) != 1 or list(reply.prompt_token_ids) != prompts[q]:
                raise ValueError('Native prompt identity or request geometry changed')
            result, = reply.outputs
            ids = list(result.token_ids)
            rows.append({'q':q, 'slot':slot, 'seed':seed, 'source_row_id':questions[q]['source_row_id'],
                         'token_ids':ids, 'tokens':len(ids), 'text':result.text, 'finish_reason':result.finish_reason})
        proof = observer.reconstruct(rows) if capture else None
        if capture and (proof['vocab_size'] != VOCAB or proof['captured_decode_tokens'] != sum(row['tokens'] for row in rows)):
            raise ValueError('Llama committed token rows or full vocabulary width changed')
        for row in rows:
            row.pop('certainty_trace_fp32', None)
        return rows, generation, perf_counter() - started, proof

    sent = ticket_grid(8, 1)
    decode(sent, False, 8, True, reference_steps=4)
    plain, _, plain_wall, _ = decode(sent, False, 128, False)
    observed, _, observed_wall, sentinel = decode(sent, False, 128, True, reference_steps=4)
    if [row['token_ids'] for row in plain] != [row['token_ids'] for row in observed]:
        raise ValueError('Triton observer changed a seeded native completion')
    atomic_json(args.out / 'prompts.json', prompts)
    device = {'gpu': GPU, 'gpu_uuid': UUIDS[GPU], 'vllm': version('vllm'), 'torch': torch.__version__,
              'dtype': 'bfloat16', 'kv_blocks': cfg.num_gpu_blocks, 'kv_block_size': cfg.block_size,
              'max_scheduled': cap, 'lora_runtime': False, 'native_v0': True}
    contract = args.out / 'contract.json'
    atomic_json(contract, {'arm':args.arm, 'dev_sha256':DEV_SHA, 'seed':PRIMARY, 'modes':MODES,
                 'test_used':False, 'device':device, 'overlay_manifest_sha256':overlay_sha,
                 'model_config_sha256':MODEL_HASHES['config.json'], 'setup_s':setup,
                 'prompt_ids_sha256':digest(args.out / 'prompts.json'), 'certainty_sentinel':sentinel | {
                     'plain_wall_s':plain_wall, 'observed_wall_s':observed_wall, 'identical_tickets':len(plain)},
                 'sampling':{'cap':LIMIT, 'temperature':TEMPERATURE, 'top_p':TOP_P}})
    metrics = {}
    for name, k, greedy in MODES:
        atomic_json(args.out / 'progress.json', {'status':'RUNNING', 'mode':name, 'finished':list(metrics)})
        rows, generation, wall, proof = decode(ticket_grid(len(questions), k), greedy, LIMIT, True)
        by_q = defaultdict(list)
        for row in rows:
            outcome = grade(row['text'], questions[row['q']])
            row.update(answer=outcome['normalized_key'], correct=outcome['normalized_correct'],
                       strict_answer=outcome['strict_answer'], strict_correct=outcome['strict_correct'],
                       periodic_repetition=repeats(row['token_ids']))
            by_q[row['q']].append(row)
        ties = [certainty_tie_correct(by_q[q]) for q in range(len(questions))]
        receipt = {'status':'COMPLETE', 'arm':args.arm, 'mode':name, 'rows':rows, 'preemptions':0,
                   'generated_tokens':sum(row['tokens'] for row in rows), 'certainty_count':proof['captured_decode_tokens'],
                   'generation_wall_s':generation, 'service_wall_s':wall, 'certainty':proof}
        path = args.out / f'{name}.json'
        atomic_json(path, receipt)
        metrics[name] = score(receipt) | {'receipt_sha256':digest(path), 'certainty_correctness':ties,
                         'certainty_tie_accuracy_pct':100 * sum(ties) / len(ties),
                         'certainty_tie_delta':paired(ties, score(receipt)['correctness'])}
        print(args.arm, name, metrics[name]['accuracy_pct'], metrics[name]['certainty_tie_accuracy_pct'],
              round(wall, 2), 'preemptions=0', flush=True)
    atomic_json(args.out / 'summary.json', {'status':'COMPLETE','contract_sha256':digest(contract), 'modes':metrics})
    atomic_json(args.out / 'progress.json', {'status':'COMPLETE','finished':list(metrics)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--base', type=Path, default=MODEL)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--dev', type=Path)
    parser.add_argument('--arm', choices=('base', 'top8'))
    parser.add_argument('--audit-pair', action='store_true')
    args = parser.parse_args()
    if args.audit_pair:
        atomic_json(args.out / 'audited_summary.json', read_summaries(args.out))
    elif args.model and args.dev and args.arm:
        evaluate(args)
    else:
        parser.error('Expected a complete native arm or --audit-pair')
