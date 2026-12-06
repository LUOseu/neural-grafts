"""Sample complete G groups from the live same-process Qwen/PEFT policy."""

import math
from time import perf_counter


def left_pad(prompts, g, pad):
    if not prompts or any(not row for row in prompts) or g < 1:
        raise ValueError('Nonempty prompt groups and a positive sample count are required')
    width = max(map(len, prompts))
    ids, masks = [], []
    for row in prompts:
        n = width - len(row)
        ids.extend([[pad] * n + list(row) for _ in range(g)])
        masks.extend([[0] * n + [1] * len(row) for _ in range(g)])
    return ids, masks


def committed(tokens, logprobs, eos, cap):
    if len(tokens) != len(logprobs) or not 0 < len(tokens) <= cap:
        raise ValueError('The sampled token and behavior-probability streams are not aligned')
    n = next((i+1 for i, token in enumerate(tokens) if token in eos), None)
    if n is None and len(tokens) != cap:
        raise ValueError('Completion terminated without an original sampled EOS or the generation cap')
    stop = n is not None
    n = n if stop else cap
    chosen = logprobs[:n]
    if any(not math.isfinite(value) or value > .0001 for value in chosen):
        raise ValueError('Invalid original behavior log probability')
    return list(tokens[:n]), 'stop' if stop else 'length', list(chosen)


class CurrentPolicyRollout:
    """Keep the same live module and return chosen log probabilities under its behavior law."""

    def __init__(self, model, temperature=.8, max_sequences=32):
        import torch

        if not math.isfinite(temperature) or temperature <= 0. or max_sequences < 1:
            raise ValueError('Positive rollout temperature and sequence capacity are required')
        device = next(model.parameters()).device
        if device.type != 'cuda':
            raise ValueError('The actual live-policy runtime requires CUDA')
        config = model.generation_config
        eos_id = config.eos_token_id
        eos = [eos_id] if isinstance(eos_id, int) else eos_id
        if not eos or any(not isinstance(tok, int) or tok < 0 for tok in eos):
            raise ValueError('Expected explicit frozen EOS ids on the model generation config')
        self.eos = set(eos)
        self.eos_tensor = torch.tensor(sorted(self.eos), device=device, dtype=torch.long)
        self.pad = config.pad_token_id if config.pad_token_id is not None else min(self.eos)
        self.torch, self.model, self.device = torch, model, device
        self.temperature, self.max_sequences = temperature, max_sequences
        self.last_stats = None

    def __call__(self, prompt_ids, step_seed, g, cap):
        return self.groups([prompt_ids], step_seed, g, cap)[0]

    def groups(self, prompt_ids_list, seed, g, cap):
        if not prompt_ids_list or not 0 < g <= self.max_sequences or cap <= 0 or not 0 <= seed < 2**63:
            raise ValueError('Invalid rollout group, seed or cap')
        torch = self.torch
        group_cap = self.max_sequences // g
        results, calls = [], 0
        previous = self.model.training
        self.model.eval()
        torch.cuda.synchronize()
        started = perf_counter()
        try:
            with torch.inference_mode():
                for first in range(0, len(prompt_ids_list), group_cap):
                    groups, n_calls = self._batch(prompt_ids_list[first:first+group_cap],
                                                  (seed + first * 104729) % 2**63, g, cap)
                    results.extend(groups)
                    calls += n_calls
                torch.cuda.synchronize()
        finally:
            self.model.train(previous)
        self.last_stats = {'backend': 'same_process_transformers_kv_live_peft',
                           'scheduler': None, 'groups':len(results), 'completions':len(results)*g,
                           'forward_decode_iterations':calls,
                           'native_generated_tokens':sum(len(t[0]) for group in results for t in group),
                           'temperature':self.temperature,'top_p':1.,'top_k':0,'generation_cap':cap,
                           'allocated_gpu_wall_s':perf_counter()-started}
        return results

    def _batch(self, prompts, seed, g, cap):
        torch = self.torch
        padded, attended = left_pad(prompts, g, self.pad)
        ids = torch.tensor(padded, device=self.device, dtype=torch.long)
        mask = torch.tensor(attended, device=self.device, dtype=torch.long)
        positions = (mask.cumsum(-1)-1).clamp_min_(0)
        rng = torch.Generator(device=self.device).manual_seed(seed)
        live = torch.ones(len(ids), dtype=torch.bool, device=self.device)
        tokens, logp = [], []
        past = None
        for _ in range(cap):
            result = self.model(input_ids=ids, attention_mask=mask, position_ids=positions,
                                past_key_values=past, use_cache=True, logits_to_keep=1)
            if result.logits.shape[:2] != (len(padded),1) or result.past_key_values is None:
                raise RuntimeError('The Qwen one-row readout or KV-cache contract changed')
            past = result.past_key_values
            lp = (result.logits[:,-1].float() / self.temperature).log_softmax(-1)
            chosen = torch.multinomial(lp.exp(), 1, generator=rng).squeeze(1)
            tokens.append(chosen)
            logp.append(lp.gather(1,chosen[:,None]).squeeze(1))
            mask = torch.cat((mask,live[:,None].to(mask.dtype)),dim=1)
            live = live & ~torch.isin(chosen,self.eos_tensor)
            if not bool(live.any()):
                break
            ids = torch.where(live,chosen,self.pad).unsqueeze(1)
            positions = (mask.sum(-1,keepdim=True)-1).clamp_min_(0)
        originals = torch.stack(tokens,dim=1).cpu().tolist()
        scores = torch.stack(logp,dim=1).cpu().tolist()
        completions = [committed(row,lp,self.eos,cap) for row,lp in zip(originals,scores)]
        return [completions[i:i+g] for i in range(0,len(completions),g)],len(tokens)
