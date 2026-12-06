#!/usr/bin/env python3
"""Frozen BF16 vLLM runtime with deterministic, unmerged rank-4/8 adapters."""

import fcntl
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

from formal_discovery import atomic_json
from speclr_smoke import draw_spec, save_adapter, target_modules


def decode_descriptor(perturbation, family):
    if len(perturbation) == 2:
        seed, rms = perturbation
        sign = 1
    elif len(perturbation) == 4:
        seed, rms, family, sign = perturbation
    else:
        raise ValueError('Expected (seed, RMS) or (seed, RMS, family, sign)')
    if family not in ('gaussian', 'speclr') or sign not in (-1, 1) or not math.isfinite(rms) or rms <= 0:
        raise ValueError('Invalid low-rank perturbation descriptor')
    return int(seed), float(rms), family, int(sign)


class LoRARuntime:
    def __init__(self, contract, split, *, enable_lora=True):
        os.environ['VLLM_USE_V1'] = '0'
        sys.path.insert(0, contract['official_checkout'])
        import torch
        from data_handlers.countdown import CountdownHandler, SYSTEM_MESSAGE, USER_TEMPLATE
        from vllm import LLM, SamplingParams, __version__
        from vllm.lora.request import LoRARequest

        self.contract, self.split, self.torch = contract, split, torch
        self.enable_lora = enable_lora
        self.rank = contract.get('rank', 8)
        self.sampling, self.request = SamplingParams, LoRARequest
        self.handler = CountdownHandler()
        self.adapter_dir = Path(contract['adapter_dir']).resolve()
        self.adapter_dir.mkdir(parents=True, exist_ok=True)
        self._requests = {}
        self._shapes = None
        self._device_peak = 0
        self.vllm_version = __version__
        started = time.perf_counter()
        active = contract.get('max_loras', 4)
        adapter_options = {'max_lora_rank': contract.get('max_lora_rank', self.rank),
                           'max_loras': active, 'max_cpu_loras': max(8, active)} if enable_lora else {}
        self.engine = LLM(
            model=contract['model'], dtype='bfloat16', tensor_parallel_size=1,
            enable_lora=enable_lora, **adapter_options,
            enforce_eager=True, enable_prefix_caching=False, disable_log_stats=True,
            gpu_memory_utilization=contract.get('gpu_util', .80), max_model_len=contract.get('max_model_len', 2048),
            max_num_seqs=contract.get('max_num_seqs', 48), max_num_batched_tokens=contract.get('max_num_batched_tokens', 4096),
        )
        tokenizer = self.engine.get_tokenizer()
        self.prompts = {
            name: [tokenizer.apply_chat_template([
                {'role': 'system', 'content': SYSTEM_MESSAGE},
                {'role': 'user', 'content': USER_TEMPLATE.format(numbers=item['numbers'], target=item['target'])},
            ], tokenize=False, add_generation_prompt=True) for item in split[name]]
            for name in ('support', 'dev', 'test')
        }
        self._base_probe = self._probe_tokens()
        self.setup_s = time.perf_counter() - started
        self.memory_snapshot()

    def _probe_tokens(self):
        outputs = self.engine.generate(self.prompts['support'][:2],
                                       self.sampling(temperature=0, max_tokens=16), use_tqdm=False)
        return [list(out.outputs[0].token_ids) for out in outputs]

    def verify_base(self):
        after = self._probe_tokens()
        if after != self._base_probe:
            raise RuntimeError('Frozen-base greedy probe changed after adapter requests')
        return {'base_token_ids_identical': True, 'base_token_ids': after}

    def memory_snapshot(self):
        free, total = self.torch.cuda.mem_get_info()
        self._device_peak = max(self._device_peak, total - free)
        return {'device_total_bytes': total, 'device_live_bytes': total - free,
                'device_peak_observed_bytes': self._device_peak,
                'torch_peak_allocated_bytes': self.torch.cuda.max_memory_allocated(),
                'torch_peak_reserved_bytes': self.torch.cuda.max_memory_reserved()}

    def projection_shapes(self):
        if self._shapes is None:
            from accelerate import init_empty_weights
            from transformers import AutoConfig, AutoModelForCausalLM

            config = AutoConfig.from_pretrained(self.contract['model'], local_files_only=True)
            with init_empty_weights():
                model = AutoModelForCausalLM.from_config(config)
            modules = target_modules(model, self.contract.get('layer_fraction', .25), self.torch)
            self._shapes = {name: tuple(module.weight.shape) for name, module in modules.items()}
        return self._shapes

    def adapter_request(self, perturbation):
        if perturbation is None:
            return None
        if not self.enable_lora:
            raise ValueError('This engine was initialized for Base-only generation')
        from hashlib import sha256

        seed, rms, family, sign = decode_descriptor(perturbation, self.contract.get('family', 'gaussian'))
        spec = {'seed': seed, 'rms': rms, 'family': family, 'sign': sign,
                'rank': self.rank, 'layer_fraction': self.contract.get('layer_fraction', .25), 'model': self.contract['model'],
                'model_config_sha256': self.contract.get('model_config_sha256')}
        key = sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:20]
        if key in self._requests:
            return self._requests[key]
        path = self.adapter_dir / key
        locks = self.adapter_dir / '.claims'
        locks.mkdir(exist_ok=True)
        with (locks / f'{key}.lock').open('a') as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            if not path.exists():
                factors = {name: draw_spec(name, shape, self.rank, family, seed, rms)
                           for name, shape in self.projection_shapes().items()}
                with tempfile.TemporaryDirectory(dir=self.adapter_dir, prefix='.export-') as work:
                    temp = Path(work) / key
                    save_adapter(temp, self.contract['model'], self.rank, factors, sign)
                    atomic_json(temp / 'thrift_adapter.json', spec)
                    temp.rename(path)
            if not (path / 'adapter_model.safetensors').is_file() or json.loads(
                    (path / 'thrift_adapter.json').read_text()) != spec:
                raise ValueError(f'Incomplete or mismatched adapter {path}')
        request = self.request(key, len(self._requests) + 1, str(path))
        self._requests[key] = request
        return request

    def score(self, text, item):
        answer, valid, _ = self.handler.extract_answer_for_voting(text, item['numbers'])
        answer = answer if valid else ''
        return answer, bool(answer and self.handler.is_voted_answer_correct(answer, item)), float(self.handler.compute_reward(text, item))

    def generate(self, split_name, assignments, temperature=0.0, perturbation=None, stream=0, max_tokens=None):
        requests = [(slot, q, perturbation) for slot, q in assignments]
        return self.generate_mixed(split_name, requests, temperature, stream, max_tokens)

    def generate_mixed(self, split_name, requests, temperature=0.0, stream=0, max_tokens=None):
        """Submit all given (voter slot, question, adapter descriptor) requests together."""
        if not requests:
            return []
        active = {tuple(perturbation) for _, _, perturbation in requests if perturbation is not None}
        if len(active) > self.contract.get('max_loras', 4):
            raise ValueError('A mixed batch exceeds the registered active-adapter limit')
        prompts = [self.prompts[split_name][q] for _, q, _ in requests]
        settings = [self.sampling(
            temperature=temperature, top_p=.95 if temperature else 1.0,
            seed=(self.contract['seed'] + stream * 10**7 + slot * 10**4 + q) % (2**31),
            max_tokens=self.contract['max_tokens'] if max_tokens is None else max_tokens,
        ) for slot, q, _ in requests]
        adapters = [self.adapter_request(perturbation) for _, _, perturbation in requests] if active else None
        outputs = self.engine.generate(prompts, settings, lora_request=adapters, use_tqdm=False)
        if len(outputs) != len(requests):
            raise RuntimeError('Generation returned an incomplete ballot batch')
        rows = []
        for (slot, q, _), output in zip(requests, outputs):
            prediction = output.outputs[0]
            answer, correct, reward = self.score(prediction.text, self.split[split_name][q])
            rows.append({'q': q, 'member': slot, 'answer': answer, 'correct': correct, 'reward': reward,
                         'tokens': len(prediction.token_ids), 'prompt_tokens': len(output.prompt_token_ids)})
        return rows
