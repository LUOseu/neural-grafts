#!/usr/bin/env python3
"""Probe one antithetic late-layer rank-4 pair on disjoint Countdown support."""

import argparse
import json
from pathlib import Path
import sys
import time

from countdown_smoke import make_splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--official-checkout', type=Path, required=True)
    parser.add_argument('--support', type=Path, required=True)
    parser.add_argument('--test', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=2861)
    parser.add_argument('--max-tokens', type=int, default=384)
    args = parser.parse_args()
    sys.path.insert(0, str(args.official_checkout.resolve()))
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from data_handlers.countdown import CountdownHandler, SYSTEM_MESSAGE, USER_TEMPLATE
    from measure_shared_prefix import MemberPatch, build_delta, linear_weight_names

    torch.set_num_threads(2)
    device = 'cuda'
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        str(args.model), torch_dtype=torch.bfloat16, device_map='cuda', local_files_only=True,
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), padding_side='left', local_files_only=True)
    startup_s = time.perf_counter() - t0
    questions, _, _ = make_splits(args.support, args.test, 6, 12, 1, args.seed)
    prompts = [tokenizer.apply_chat_template([
        {'role': 'system', 'content': SYSTEM_MESSAGE},
        {'role': 'user', 'content': USER_TEMPLATE.format(numbers=q['numbers'], target=q['target'])},
    ], tokenize=False, add_generation_prompt=True) for q in questions]
    batch = tokenizer(prompts, return_tensors='pt', padding=True, add_special_tokens=False).to(device)
    handler = CountdownHandler()
    weight_names = linear_weight_names(model)
    plus, info = build_delta(list(model.named_parameters()), args.seed, 0.001, 'rank', 4, .25,
                             'last', 'global', device, restrict_to=weight_names, layer_only=True)
    # Flip the left factor. For the non-factorized 1-D tensors flip their delta tensor.
    minus = {name: (kind, -a, b, scale) for name, (kind, a, b, scale) in plus.items()}

    def run():
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(**batch, max_new_tokens=args.max_tokens, do_sample=False,
                                    pad_token_id=tokenizer.pad_token_id)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        outputs = output[:, batch['input_ids'].shape[1]:].tolist()
        eos = model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else eos
        for index, ids in enumerate(outputs):
            first_eos = next((i for i, token in enumerate(ids) if token in eos), len(ids) - 1)
            outputs[index] = ids[:first_eos + 1]
        return elapsed, outputs

    model.generate(**{key: value[:1] for key, value in batch.items()}, max_new_tokens=4,
                   do_sample=False, pad_token_id=tokenizer.pad_token_id)
    results = {}
    print(f'Loaded Qwen and built rank-4 pair in {startup_s:.2f}s', flush=True)
    for arm, factors in [('base', None), ('plus', plus), ('minus', minus)]:
        if factors is None:
            elapsed, outputs = run()
        else:
            with MemberPatch(model, factors, mode='rank'):
                elapsed, outputs = run()
        texts = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        rows = [dict(question=q, tokens=len(ids), reward=handler.compute_reward(text, q),
                     correct=handler.is_answer_correct(text, q), response=text)
                for q, ids, text in zip(questions, outputs, texts)]
        results[arm] = {'seconds': elapsed, 'generated_tokens': sum(row['tokens'] for row in rows),
                        'correct': sum(row['correct'] for row in rows), 'rows': rows}
        print(arm, f'{elapsed:.2f}s', results[arm]['generated_tokens'], results[arm]['correct'], flush=True)
    args.out.write_text(json.dumps({'model': str(args.model), 'seed': args.seed, 'startup_s': startup_s,
                                    'max_tokens': args.max_tokens,
                                    'factor_info': info, 'arms': results}, indent=2) + '\n')


if __name__ == '__main__':
    main()
