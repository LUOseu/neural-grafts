#!/usr/bin/env python3
"""Run RMS-matched, unmerged Gaussian/SpecLR sign-pair controls on one GPU."""

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time

import numpy as np


def stable_seed(seed, name):
    digest = hashlib.blake2b(f'{seed}:{name}'.encode(), digest_size=8).digest()
    return int.from_bytes(digest, byteorder='little')


def orthogonal_columns(matrix):
    q, r = np.linalg.qr(matrix, mode='reduced')
    signs = np.where(np.diag(r) < 0, -1, 1)
    return (q * signs * math.sqrt(matrix.shape[0])).astype(np.float32)


@dataclass(frozen=True)
class LoRASpec:
    left: np.ndarray
    right: np.ndarray
    scale: float
    raw_projected_rms: float
    target_rms: float

    def peft_tensors(self, sign):
        # PEFT spells its up-projection B. Its sign is the mathematical left factor's sign.
        return self.right.T.copy(), (self.left * (sign * self.scale)).astype(np.float32)


def draw_spec(name, shape, rank, family, seed, rms):
    m, n = shape
    if rank <= 0 or rank > min(m, n) or rms <= 0 or family not in ('gaussian', 'speclr'):
        raise ValueError('Invalid dimensions, rank, family or RMS')
    left, right = (
        np.random.default_rng(stable_seed(seed, f'{name}:{side}')).standard_normal((dim, rank)).astype(np.float32)
        for side, dim in (('left', m), ('right', n))
    )
    if family == 'speclr':
        left, right = orthogonal_columns(left), orthogonal_columns(right)
    # Gram trace computes ||LR^T||_F without materializing the dense perturbation.
    wide_left, wide_right = left.astype(np.float64), right.astype(np.float64)
    left_gram = np.einsum('ij,ik->jk', wide_left, wide_left, optimize=False)
    right_gram = np.einsum('ij,ik->jk', wide_right, wide_right, optimize=False)
    square = np.sum(left_gram * right_gram)
    projected_rms = math.sqrt(float(square) / (m * n * rank))
    scale = (rms / projected_rms) / math.sqrt(rank)
    return LoRASpec(left, right, scale, projected_rms, rms)


def perturbations(seed):
    return {'first': (seed, 1), 'flip': (seed, -1), 'independent': (stable_seed(seed, 'independent'), 1)}


def make_factors(shapes, rank, family, seed, rms, sign, torch):
    specs = {name: draw_spec(name, shape, rank, family, seed, rms) for name, shape in shapes.items()}
    factors = {
        name + '.weight': ('rank', torch.from_numpy(spec.left).to('cuda'),
                          torch.from_numpy(spec.right).to('cuda'), sign * spec.scale)
        for name, spec in specs.items()
    }
    checksum = hashlib.sha256()
    for name, spec in specs.items():
        checksum.update(name.encode())
        checksum.update(spec.left.tobytes())
        checksum.update(spec.right.tobytes())
    size = sum(spec.left.nbytes + spec.right.nbytes for spec in specs.values())
    return factors, specs, size, checksum.hexdigest()


def save_adapter(directory, model_path, rank, specs, sign):
    from safetensors.numpy import save_file

    directory.mkdir(parents=True, exist_ok=False)
    state = {}
    for name, spec in specs.items():
        down, up = spec.peft_tensors(sign)
        state[f'base_model.model.{name}.lora_A.weight'] = down
        state[f'base_model.model.{name}.lora_B.weight'] = up
    save_file(state, str(directory / 'adapter_model.safetensors'))
    config = {'base_model_name_or_path': str(model_path), 'peft_type': 'LORA', 'task_type': 'CAUSAL_LM',
              'inference_mode': True, 'bias': 'none', 'use_rslora': False, 'r': rank, 'lora_alpha': rank,
              'lora_dropout': 0.0, 'target_modules': sorted({n.rsplit('.', 1)[-1] for n in specs}),
              'layers_to_transform': sorted({int(n.split('.')[2]) for n in specs}), 'layers_pattern': 'layers'}
    (directory / 'adapter_config.json').write_text(json.dumps(config, indent=2) + '\n')


def load_questions(path, support_count, test_count):
    raw = json.loads(path.read_text())
    support, test = raw['support'][:support_count], raw['test'][:test_count]
    if len(support) < support_count or len(test) < test_count:
        raise ValueError('Not enough support or held-out questions')
    def signature(question):
        return tuple(sorted(question['numbers'])), str(question['target'])
    combined = [signature(q) for q in support + test]
    if len(combined) != len(set(combined)):
        raise ValueError('Support and held-out smoke prompts must be distinct')
    return support, test


def target_modules(model, fraction, torch):
    pattern = re.compile(r'^model\.layers\.(\d+)\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)$')
    count = len(model.model.layers)
    first = count - max(1, math.ceil(count * fraction))
    selected = {}
    for name, module in model.named_modules():
        match = pattern.fullmatch(name)
        if isinstance(module, torch.nn.Linear) and match and int(match[1]) >= first:
            selected[name] = module
    if not selected:
        raise ValueError('No supported Qwen, Llama or Mistral projection modules were found')
    return selected


def weight_checksum(modules, torch):
    checksum = hashlib.sha256()
    for name, module in modules.items():
        value = module.weight.detach().cpu().contiguous()
        checksum.update(name.encode())
        checksum.update(value.view(-1).view(torch.uint8).numpy())
    return checksum.hexdigest()


def elapsed_gpu(torch, callback):
    torch.cuda.synchronize()
    started = time.perf_counter()
    value = callback()
    torch.cuda.synchronize()
    return value, time.perf_counter() - started


def score_batch(runner, batch, questions, max_tokens, torch):
    model, tokenizer, handler = runner
    generated, gpu_s = elapsed_gpu(torch, lambda: model.generate(
        **batch, max_new_tokens=max_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id,
    ))
    tokens = generated[:, batch['input_ids'].shape[1]:].tolist()
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or [])
    trimmed = [row[:next((i + 1 for i, token in enumerate(row) if token in eos), len(row))] for row in tokens]
    rows = []
    for q, ids, answer in zip(questions, trimmed, tokenizer.batch_decode(trimmed, skip_special_tokens=True)):
        rows.append({'question': q, 'tokens': len(ids), 'reward': float(handler.compute_reward(answer, q)),
                     'correct': bool(handler.is_answer_correct(answer, q)), 'response': answer})
    return {'allocated_gpu_s': gpu_s, 'generated_tokens': sum(row['tokens'] for row in rows),
            'answer_correct': sum(row['correct'] for row in rows),
            'reward': sum(row['reward'] for row in rows), 'rows': rows}


def run(args):
    sys.path.insert(0, str(args.official_checkout.resolve()))
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from data_handlers.countdown import CountdownHandler, SYSTEM_MESSAGE, USER_TEMPLATE
    from measure_shared_prefix import MemberPatch

    if not torch.cuda.is_available():
        raise RuntimeError('A visible CUDA GPU is required')
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        str(args.model), torch_dtype=torch.bfloat16, device_map='cuda', local_files_only=True,
    ).eval().requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), padding_side='left', local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    torch.cuda.synchronize()
    startup_s = time.perf_counter() - started
    baseline_bytes = torch.cuda.memory_allocated()
    modules = target_modules(model, args.layer_fraction, torch)
    shapes = {name: tuple(module.weight.shape) for name, module in modules.items()}
    before = weight_checksum(modules, torch)
    support, test = load_questions(args.split, args.support, args.test)
    encoded_batches = []
    for panel in (support, test):
        chats = [[{'role': 'system', 'content': SYSTEM_MESSAGE},
                  {'role': 'user', 'content': USER_TEMPLATE.format(numbers=q['numbers'], target=q['target'])}]
                 for q in panel]
        prompts = [tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True) for chat in chats]
        encoded_batches.append(tokenizer(prompts, return_tensors='pt', padding=True, add_special_tokens=False).to('cuda'))
    dev_batch, test_batch = encoded_batches
    runner = model, tokenizer, CountdownHandler()
    with torch.inference_mode():
        model.generate(**{k: v[:1] for k, v in dev_batch.items()}, max_new_tokens=4, do_sample=False,
                       pad_token_id=tokenizer.pad_token_id)
        baseline = score_batch(runner, dev_batch, support, args.max_tokens, torch)

    all_runs = []
    for rank in args.ranks:
        for family in ('gaussian', 'speclr'):
            for seed in args.seeds:
                specs = perturbations(seed)
                records, held = {}, {}
                for label, (draw, sign) in specs.items():
                    def generate_factors():
                        return make_factors(shapes, rank, family, draw, args.rms, sign, torch)
                    (factors, arrays, bytes_, digest), prep_s = elapsed_gpu(torch, generate_factors)
                    if args.adapter_dir:
                        save_adapter(args.adapter_dir / f'{family}_r{rank}_{seed}_{label}', args.model, rank, arrays, sign)
                    with torch.inference_mode(), MemberPatch(model, factors, mode='rank'):
                        record = score_batch(runner, dev_batch, support, args.max_tokens, torch)
                    records[label] = record | {'seed': draw, 'sign': sign, 'factor_bytes': bytes_,
                                               'factor_sha256_ignoring_sign': digest, 'factor_prepare_gpu_s': prep_s}
                    del factors, arrays
                comparisons = {}
                for mode, second in (('antithetic', 'flip'), ('independent', 'independent')):
                    picked = 'first' if records['first']['reward'] >= records[second]['reward'] else second
                    if picked not in held:
                        draw, sign = specs[picked]
                        (factors, _, _, _), prep_s = elapsed_gpu(
                            torch, lambda: make_factors(shapes, rank, family, draw, args.rms, sign, torch))
                        with torch.inference_mode(), MemberPatch(model, factors, mode='rank'):
                            held[picked] = score_batch(runner, test_batch, test, args.max_tokens, torch)
                        held[picked]['factor_prepare_gpu_s'] = prep_s
                        del factors
                    stages = (records['first'], records[second], held[picked])
                    comparisons[mode] = {
                        'selected_on_support': picked, 'candidate_question_pairs': 2 * len(support),
                        'heldout_question_pairs': len(test), 'heldout_correct': held[picked]['answer_correct'],
                        'standalone_gpu_s': sum(row['allocated_gpu_s'] + row['factor_prepare_gpu_s'] for row in stages),
                        'standalone_generated_tokens': sum(row['generated_tokens'] for row in stages),
                    }
                if records['first']['factor_sha256_ignoring_sign'] != records['flip']['factor_sha256_ignoring_sign']:
                    raise RuntimeError('Sign flip changed the unsigned projection')
                all_runs.append({'rank': rank, 'family': family, 'seed': seed, 'candidates': records,
                                 'first_below_base': records['first']['reward'] < baseline['reward'],
                                 'heldout_selected': held, 'comparisons': comparisons})
                print(f'Completed {family} rank={rank} seed={seed}', flush=True)
    after = weight_checksum(modules, torch)
    if before != after:
        raise RuntimeError('The base projection weights drifted during unmerged probes')
    props = torch.cuda.get_device_properties(0)
    result = {'stage': 'engineering smoke', 'model': str(args.model.resolve()), 'gpu': props.name,
              'gpu_total_bytes': props.total_memory, 'model_live_allocated_bytes': baseline_bytes,
              'peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
              'startup_s': startup_s, 'dtype': 'bfloat16', 'torch': torch.__version__, 'numpy': np.__version__,
              'layer_fraction': args.layer_fraction, 'projection_count': len(modules), 'base_projection_sha256': before,
              'projection_sha256_after': after, 'target_per_tensor_delta_rms': args.rms, 'max_tokens': args.max_tokens,
              'data_sha256': hashlib.sha256(args.split.read_bytes()).hexdigest(), 'baseline_support': baseline, 'runs': all_runs}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--official-checkout', required=True, type=Path)
    parser.add_argument('--split', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--adapter-dir', type=Path)
    parser.add_argument('--ranks', nargs='+', type=int, default=(4, 8))
    parser.add_argument('--seeds', nargs='+', type=int, default=(2861,))
    parser.add_argument('--rms', type=float, default=.001)
    parser.add_argument('--layer-fraction', type=float, default=.25)
    parser.add_argument('--support', type=int, default=4)
    parser.add_argument('--test', type=int, default=4)
    parser.add_argument('--max-tokens', type=int, default=384)
    args = parser.parse_args()
    if not 0 < args.layer_fraction <= 1 or min(args.support, args.test, args.max_tokens) < 1:
        parser.error('Layer fraction, support, test and token limits must be positive')
    run(args)


if __name__ == '__main__':
    main()
