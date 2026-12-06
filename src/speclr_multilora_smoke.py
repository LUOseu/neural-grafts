#!/usr/bin/env python3
"""Check mixed rank-4/rank-8 adapter requests on one frozen vLLM base."""

import argparse
import json
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--official-checkout', type=Path, required=True)
    parser.add_argument('--split', type=Path, required=True)
    parser.add_argument('--adapter', type=Path, required=True, nargs=2)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--gpu-util', type=float, default=.84)
    parser.add_argument('--max-tokens', type=int, default=128)
    args = parser.parse_args()

    sys.path.insert(0, str(args.official_checkout.resolve()))
    from data_handlers.countdown import CountdownHandler, SYSTEM_MESSAGE, USER_TEMPLATE
    import torch
    from vllm import LLM, SamplingParams, __version__
    from vllm.lora.request import LoRARequest

    for directory in args.adapter:
        cfg = json.loads((directory / 'adapter_config.json').read_text())
        if cfg['lora_alpha'] != cfg['r'] or not (directory / 'adapter_model.safetensors').is_file():
            raise ValueError(f'Adapter is incomplete or would apply a second scale: {directory}')
    started = time.perf_counter()
    llm = LLM(model=str(args.model), dtype='bfloat16', enforce_eager=True,
              gpu_memory_utilization=args.gpu_util, max_model_len=768, max_num_seqs=8,
              enable_lora=True, max_loras=2, max_lora_rank=8, enable_prefix_caching=False)
    setup_s = time.perf_counter() - started
    tokenizer = llm.get_tokenizer()
    split = json.loads(args.split.read_text())
    questions = split['support'][:2]
    prompts = [tokenizer.apply_chat_template([
        {'role': 'system', 'content': SYSTEM_MESSAGE},
        {'role': 'user', 'content': USER_TEMPLATE.format(numbers=q['numbers'], target=q['target'])},
    ], tokenize=False, add_generation_prompt=True) for q in questions]
    requests = [LoRARequest(p.name, i + 1, str(p.resolve())) for i, p in enumerate(args.adapter)]
    sp = SamplingParams(temperature=0, max_tokens=args.max_tokens)
    handler = CountdownHandler()

    def call(request_order):
        started = time.perf_counter()
        adapters = [r for r in request_order for _ in prompts] if any(request_order) else None
        rows = llm.generate(prompts * len(request_order), sp, lora_request=adapters, use_tqdm=False)
        elapsed = time.perf_counter() - started
        measured = []
        for i, obj in enumerate(rows):
            response = obj.outputs[0]
            measured.append({'token_ids': list(response.token_ids), 'question': questions[i % len(questions)],
                             'text': response.text, 'correct': handler.is_answer_correct(response.text,
                                                                                         questions[i % len(questions)])})
        return {'allocated_gpu_s': elapsed, 'generated_tokens': sum(len(r['token_ids']) for r in measured),
                'rows': measured}

    initial = call([None])
    mixed = call(requests)
    final = call([None])
    unchanged = all(a['token_ids'] == b['token_ids'] for a, b in zip(initial['rows'], final['rows']))
    if not unchanged:
        raise RuntimeError('The frozen-base greedy outputs changed after mixed adapter requests')
    free, total = torch.cuda.mem_get_info()
    result = {'stage': 'mixed-adapter engineering smoke', 'model': str(args.model), 'vllm': __version__,
              'gpu': torch.cuda.get_device_name(0), 'gpu_total_bytes': total, 'gpu_live_bytes': total - free,
              'gpu_utilization_setting': args.gpu_util, 'setup_s': setup_s, 'base_token_ids_identical': unchanged,
              'adapter_paths': [str(p) for p in args.adapter], 'base_before': initial, 'mixed': mixed, 'base_after': final}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
