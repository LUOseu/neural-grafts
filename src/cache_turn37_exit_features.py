#!/usr/bin/env python3
"""Frozen BF16 Qwen exit features on the agreed Turn37 support trajectories."""

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
from time import perf_counter

from formal_discovery import atomic_json, digest, read_json
from turn37_exit_heads import StreamedLMHead, checkpoint, initialize

GPU_UUID = 'GPU-12f867e4-0321-d796-ac8d-d5e97883d1f0'
MODEL_SHA = '7463bb0ea78315365e6c6b74de4e73bbcc8359dfb0c5a737584e077d42c0b03c'
TOKENIZER_SHA = 'c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539'
VOCAB_CHUNK = 8192
FEATURE_MICROBATCH = 4
STAT_ROWS = 2048


def guard_gpu(torch):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '2' or torch.cuda.device_count() != 1 or torch.cuda.is_initialized():
        raise ValueError('Exit feature collection and training are reserved on BKS GPU2')
    nvml = subprocess.check_output(['nvidia-smi', '--id=2', '--query-gpu=uuid,memory.used',
                                    '--format=csv,noheader,nounits'], text=True)
    uuid, used = (item.strip() for item in nvml.split(','))
    if uuid != GPU_UUID or int(used) >= 500 or f'GPU-{torch.cuda.get_device_properties(0).uuid}' != GPU_UUID:
        raise ValueError(f'Expected free BKS physical GPU2 {GPU_UUID}')


def save_torch(torch, path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_suffix(f'.{os.getpid()}.tmp')
    torch.save(value, scratch)
    scratch.replace(path)


def audit_offsets(length):
    count = min(16, length)
    return [i * (length - 1) // (count - 1) for i in range(count)] if count > 1 else [0]


def ticket_positions(question):
    slots = {row['slot']: row for row in question['tickets']}
    selected = {slot for slot, row in slots.items() if row['correct']}
    paired = {slot for pair in question['pairs'] for slot in pair}
    needed = {slot: list(range(len(slots[slot]['token_ids']))) for slot in selected | paired}
    if question['split'] == 'calibration':
        reference = min(slots)
        if reference not in needed:
            needed[reference] = audit_offsets(len(slots[reference]['token_ids']))
    return [slots[slot] | {'positions': wanted} for slot, wanted in sorted(needed.items())]


def batch_features(torch, model, head, prompt, tickets, pad):
    sequences = [prompt + row['token_ids'][:-1] for row in tickets]
    width = max(map(len, sequences))
    ids = torch.full((len(sequences), width), pad, dtype=torch.long, device='cuda')
    mask = torch.zeros_like(ids)
    for i, seq in enumerate(sequences):
        ids[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        mask[i, :len(seq)] = 1
    outputs = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    if outputs.dtype != torch.bfloat16:
        raise ValueError('Frozen exit hidden states are not BF16')
    begin = len(prompt) - 1
    result = {}
    for i, row in enumerate(tickets):
        offsets = torch.tensor(row['positions'], dtype=torch.long, device='cuda')
        target = torch.tensor(row['token_ids'], dtype=torch.long, device='cuda')[offsets]
        features = outputs[i, begin + offsets].contiguous()
        stats = [head.base_statistics(features[start:start + STAT_ROWS], target[start:start + STAT_ROWS])
                 for start in range(0, len(target), STAT_ROWS)]
        logz, lp, entropy = (torch.cat(values).cpu() for values in zip(*stats))
        if not torch.isfinite(logz).all() or not torch.isfinite(lp).all() or not torch.isfinite(entropy).all():
            raise ValueError('Nonfinite frozen base statistics')
        result[row['slot']] = {'h': features.cpu(), 'target': target.cpu(), 'base_lz': logz, 'base_lp': lp,
                               'entropy': entropy, 'positions': row['positions'], 'total_tokens': len(row['token_ids'])}
    return result


def cache(args, corpus):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    guard_gpu(torch)
    if digest(args.model / 'config.json') != MODEL_SHA or digest(args.model / 'tokenizer.json') != TOKENIZER_SHA:
        raise ValueError('Unexpected Qwen2.5-7B-Instruct model or tokenizer')
    path = args.out / 'cache'
    path.mkdir(parents=True, exist_ok=True)
    contract = {'bank_sha256': digest(args.bank), 'model_config_sha256': MODEL_SHA, 'tokenizer_sha256': TOKENIZER_SHA,
                'cache_source_sha256': digest(__file__), 'helper_sha256': digest(Path(__file__).with_name('turn37_exit_heads.py')),
                'dtype': 'bfloat16', 'vocabulary_chunk': VOCAB_CHUNK, 'native_prompts_and_completions': True,
                'full_rft_and_preference_completions': True, 'synthetic_eos': False,
                'gpu_uuid': GPU_UUID, 'questions': len(corpus['questions'])}
    if (path / 'contract.json').is_file() and read_json(path / 'contract.json') != contract:
        raise ValueError('Refusing to alter the frozen feature corpus')
    atomic_json(path / 'contract.json', contract)
    atomic_json(args.out / 'status.json', {'status': 'CACHE_MODEL_LOAD'})
    t = perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map={'': 'cuda'},
                                               attn_implementation='sdpa', local_files_only=True).eval()
    model.requires_grad_(False)
    weight = model.get_output_embeddings().weight
    head = StreamedLMHead(weight, VOCAB_CHUNK)
    base_path = path / 'lm_head_bf16.pt'
    if not base_path.exists():
        save_torch(torch, base_path, weight.detach().cpu())
    initial = initialize(torch, 'rank', head.hidden, head.vocab, 'cuda')
    save_torch(torch, args.out / 'checkpoints/b_zero.pt', checkpoint(initial))
    torch.cuda.synchronize()
    setup_s = perf_counter() - t
    atomic_json(path / 'setup.json', {'gpu_wall_s': setup_s, 'hidden_size': head.hidden, 'vocab_size': head.vocab,
                                    'head_weight_dtype': str(weight.dtype)})
    receipts = {}
    for i, q in enumerate(corpus['questions']):
        p = path / f'q{q["q"]:04}.pt'
        if not p.is_file():
            torch.cuda.synchronize()
            started = perf_counter()
            tickets = sorted(ticket_positions(q), key=lambda row: (len(row['token_ids']), row['slot']))
            data = {}
            with torch.inference_mode():
                for start in range(0, len(tickets), FEATURE_MICROBATCH):
                    data.update(batch_features(torch, model, head, q['prompt_token_ids'],
                                               tickets[start:start + FEATURE_MICROBATCH], tok.pad_token_id or tok.eos_token_id))
            torch.cuda.synchronize()
            elapsed = perf_counter() - started
            save_torch(torch, p, {'q': q['q'], 'source_row_id': q['source_row_id'], 'slots': data,
                                  'wall_s': elapsed, 'tokens_cached': sum(len(x['target']) for x in data.values())})
        record = torch.load(p, map_location='cpu', weights_only=True)
        if (record['q'], record['source_row_id']) != (q['q'], q['source_row_id']):
            raise ValueError('Cached feature receipt belongs to another support question')
        receipts[p.name] = {'sha256': digest(p), 'wall_s': record['wall_s'], 'tokens': record['tokens_cached']}
        atomic_json(args.out / 'status.json', {'status': 'CACHE', 'questions_done': i + 1,
                    'questions_total': len(corpus['questions']), 'tokens_cached': sum(r['tokens'] for r in receipts.values())})
        print('cache', i + 1, p.name, receipts[p.name]['tokens'], f'{record["wall_s"]:.2f}s', flush=True)
    atomic_json(path / 'summary.json', {'status': 'COMPLETE', 'contract_sha256': digest(path / 'contract.json'),
                  'head_sha256': digest(base_path), 'receipts': receipts, 'setup_wall_s': setup_s,
                  'gpu_s': sum(r['wall_s'] for r in receipts.values()),
                  'tokens_cached': sum(r['tokens'] for r in receipts.values())})
    atomic_json(args.out / 'status.json', {'status': 'CACHE_COMPLETE'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('model', 'bank', 'out'):
        parser.add_argument(f'--{key}', required=True, type=Path)
    args = parser.parse_args()
    from turn37_data import load_data

    corpus = load_data(args.bank)
    if len(corpus['questions']) != 120 or {q['split'] for q in corpus['questions']} != {'fit', 'calibration'}:
        raise ValueError('Expected only the frozen 96/24 support panels')
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'cache.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cache(args, corpus)


if __name__ == '__main__':
    main()
