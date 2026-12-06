"""Batched one-pass trajectory capture and residual steering for frozen Qwen2.5."""

import inspect
import re
import sys
import time
from contextlib import ExitStack

import numpy as np

from formal_discovery import Runtime

SITES = ('last', 'mean', 'think_end', 'answer_end')
BOX_SITES = ('pre_boxed', 'reasoning_mean')
BOX_OPEN = re.compile(r'\\(?:boxed|fbox)\s*\{')
TOP_P = .95
MARKERS = {'think_end': '</think>', 'answer_end': '</answer>'}


def per_ticket_seed(seed, stream, assignment):
    slot, question = assignment
    if min(seed, stream, slot, question) < 0:
        raise ValueError('Ticket coordinates and search seed must be nonnegative')
    return int(np.random.SeedSequence((seed, stream, slot, question)).generate_state(1, dtype=np.uint64)[0])


def decode(tokenizer, token_ids):
    return tokenizer.decode(token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def emission_site(tokenizer, token_ids, text, marker):
    """Return the forward-step index that emitted the token closing the first marker."""
    start = text.find(marker)
    if start < 0:
        return None
    marker_end = start + len(marker)
    low, high = 1, len(token_ids)
    while low < high:
        middle = (low + high) // 2
        prefix = decode(tokenizer, token_ids[:middle])
        if prefix.find(marker) == start and len(prefix) >= marker_end:
            high = middle
        else:
            low = middle + 1
    return low - 1


def boxed_open_step(tokenizer, token_ids, text, *, last=False):
    """Index of the token containing the opening marker's backslash."""
    matches = list(BOX_OPEN.finditer(text))
    if not matches:
        return None
    start = matches[-1 if last else 0].start()
    low, high = 1, len(token_ids)
    while low < high:
        middle = (low + high) // 2
        prefix = decode(tokenizer, token_ids[:middle])
        if prefix[start:start+1] == text[start:start+1]:
            high = middle
        else:
            low = middle + 1
    return low - 1


def boxed_trace(trace, onset, site):
    """Row 0 represents the prompt, row i the prefix ending at token i-1."""
    if onset is None or (onset == 0 and site == 'reasoning_mean'):
        return trace[0] * float('nan')
    if site == 'pre_boxed':
        return trace[onset]
    values = trace[1:onset+1]
    return (values.float() if hasattr(values, 'float') else values).mean(axis=0)



def requested_features(layers, keys=None):
    valid = {f'l{layer}_{site}' for layer in layers for site in (*SITES, *BOX_SITES)}
    selection = ({f'l{layer}_{site}' for layer in layers for site in SITES} if keys is None else set(keys))
    if selection - valid:
        raise ValueError(f'Unknown feature keys: {sorted(selection - valid)}')
    by_layer = {layer: tuple(site for site in (*SITES, *BOX_SITES) if f'l{layer}_{site}' in selection) for layer in layers}
    return {layer: sites for layer, sites in by_layer.items() if sites}


class ContrastiveRuntime:
    """Capture features from the same KV-cached forwards that generate each sampled trajectory."""

    def __init__(self, contract, split, layers=(14, 20, 24, 27), device='cuda', *, messages=None, score=None):
        sys.path.insert(0, str(contract['official_checkout']))
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch, self.contract, self.split = torch, contract, split
        self.task, self.device = contract.get('task', 'countdown'), torch.device(device)
        self._row_score = score
        if messages is not None:
            if score is None:
                raise ValueError('Custom prompts require their own scoring callback')
        elif self.task == 'gsm8k':
            from data_handlers.gsm8k import GSM8KHandler
            self.handler = GSM8KHandler()
        else:
            from data_handlers.countdown import CountdownHandler, SYSTEM_MESSAGE, USER_TEMPLATE
            self.handler = CountdownHandler()
            self.countdown_prompt = SYSTEM_MESSAGE, USER_TEMPLATE
        start = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(contract['model'], padding_side='left', local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            contract['model'], torch_dtype=torch.bfloat16, device_map={'': str(self.device)},
            attn_implementation='sdpa', local_files_only=True,
        ).eval()
        self.model.requires_grad_(False)
        self.blocks = self.model.model.layers
        self.layers = tuple(dict.fromkeys(layers))
        if any(not 0 <= index < len(self.blocks) for index in self.layers):
            raise ValueError(f'Layer selection {self.layers} is outside the Qwen decoder')
        self.feature_dimension = self.model.config.hidden_size
        config = self.model.generation_config
        eos = config.eos_token_id or self.tokenizer.eos_token_id
        self.eos_token_ids = [eos] if isinstance(eos, int) else list(eos)
        self.pad_token_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.eos_token_ids[0]
        args = inspect.signature(self.model.forward).parameters
        self.logit_options = ({'logits_to_keep': 1} if 'logits_to_keep' in args else
                              {'num_logits_to_keep': 1} if 'num_logits_to_keep' in args else {})
        message_builder = messages or (lambda row: Runtime.messages(self, row))
        self.prompts = {
            name: [self.tokenizer.apply_chat_template(message_builder(row), tokenize=False, add_generation_prompt=True)
                   for row in split[name]]
            for name in ('support', 'dev', 'test')
        }
        self.setup_s = time.perf_counter() - start

    def _inject_and_capture(self, index, steering, traces, frame):
        def hook(module, inputs, output):
            residual = output[0] if isinstance(output, tuple) else output
            if index in steering:
                residual = residual.clone()
                # During prefill change only the final prompt position; during decode change the current token.
                residual[:, -1, :] += steering[index]
                output = (residual, *output[1:]) if isinstance(output, tuple) else residual
            if index in traces:
                traces[index][frame[0]].copy_(residual[:, -1, :])
            return output
        return hook

    def _sample_next(self, logits, temperature, uniforms):
        torch = self.torch
        if temperature == 0:
            return logits.argmax(dim=-1)
        values, indexes = torch.sort(logits / temperature, descending=True, dim=-1)
        cdf = values.softmax(dim=-1).cumsum(dim=-1)
        nucleus_end = torch.searchsorted(cdf, torch.full_like(uniforms, TOP_P)).clamp_max(cdf.size(1) - 1)
        targets = uniforms * cdf.gather(1, nucleus_end)
        # For inexact floating-point plateaus, using right insertion skips any zero-mass token.
        choice = torch.minimum(torch.searchsorted(cdf, targets, right=True), nucleus_end)
        return indexes.gather(1, choice).squeeze(1)

    def _prepare_steering(self, steering):
        prepared = {}
        for layer, vector in (steering or {}).items():
            layer, vector = int(layer), np.asarray(vector)
            if not 0 <= layer < len(self.blocks):
                raise ValueError(f'Invalid steering layer {layer}')
            if vector.shape != (self.feature_dimension,) or not np.isfinite(vector).all():
                raise ValueError(f'Steering layer {layer} requires a finite vector of width {self.feature_dimension}')
            prepared[layer] = self.torch.as_tensor(vector, dtype=self.model.dtype, device=self.device)
        return prepared

    def generate(self, panel, assignments, temperature=0.0, stream=0, steering=None, max_tokens=None,
                 feature_keys=None, prefix_cap=None, ticket_caps=None):
        """Return ordered ballot rows and float16 arrays indexed as l{layer}_{site}.

        Closing-tag features are the states that predicted the tokens completing those tags.
        Missing markers are NaN and explicitly recorded. The mean excludes prompt and EOS
        states. A continuation without an encoded generated token uses the first logit state.
        The optional ticket caps impose individual limits under a common batch ceiling.
        """
        torch = self.torch
        requested = requested_features(self.layers, feature_keys)
        if not assignments:
            return [], {f'l{layer}_{site}': np.empty((0, self.feature_dimension), dtype=np.float16)
                        for layer, sites in requested.items() for site in sites}
        if temperature < 0 or not np.isfinite(temperature):
            raise ValueError(f'Invalid decoding temperature {temperature}')
        if len(assignments) != len(set(assignments)):
            raise ValueError('One batch cannot include duplicate ticket coordinates')
        if any(slot < 0 or not 0 <= q < len(self.prompts[panel]) for slot, q in assignments):
            raise ValueError('Ticket coordinates are outside the frozen prompt panel')
        cap = self.contract['max_tokens'] if max_tokens is None else int(max_tokens)
        if cap < 1:
            raise ValueError('A positive generation cap is required')
        if ticket_caps is not None:
            if len(ticket_caps) != len(assignments) or any(
                    isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
                    or not 1 <= value <= cap for value in ticket_caps):
                raise ValueError('Ticket caps must be positive integers within the common generation cap')
        if prefix_cap is not None and not 1 <= prefix_cap < cap:
            raise ValueError('The replay prefix cap must be below the generation cap')
        needs_box = any(site in BOX_SITES for sites in requested.values() for site in sites)
        batch = len(assignments)
        with torch.inference_mode(), ExitStack() as hooks:
            prompts = [self.prompts[panel][q] for _, q in assignments]
            data = self.tokenizer(prompts, return_tensors='pt', padding=True, add_special_tokens=False)
            current = data.input_ids.to(self.device)
            prompt_mask = data.attention_mask.to(self.device)
            prompt_tokens = prompt_mask.sum(dim=1)
            limit = getattr(self.model.config, 'max_position_embeddings', None)
            if isinstance(limit, int) and current.shape[1] + cap > limit:
                raise ValueError(f'Prompt plus generation cap exceeds model context ({limit})')
            mask = torch.ones((batch, current.shape[1] + cap), device=self.device, dtype=prompt_mask.dtype)
            mask[:, :current.shape[1]] = prompt_mask
            prefix = current.shape[1]
            traces = {layer: torch.empty((cap, batch, self.feature_dimension), device=self.device,
                                         dtype=self.model.dtype) for layer in requested}
            frame = [0]
            steer = self._prepare_steering(steering)
            for layer in sorted(set(steer) | set(traces)):
                handle = self.blocks[layer].register_forward_hook(self._inject_and_capture(layer, steer, traces, frame))
                hooks.callback(handle.remove)
            length = torch.zeros(batch, dtype=torch.long, device=self.device)
            done = torch.zeros(batch, dtype=torch.bool, device=self.device)
            limits = torch.as_tensor(ticket_caps, device=self.device) if ticket_caps is not None else None
            eos = torch.tensor(self.eos_token_ids, dtype=torch.long, device=self.device)
            pad = torch.full_like(length, self.pad_token_id)
            emitted = torch.empty((batch, cap), dtype=torch.long, device=self.device)
            logprob_sum = torch.zeros(batch, device=self.device, dtype=torch.float32)
            certainty_sum = torch.zeros_like(logprob_sum)
            prefix_scores = None
            logprob_steps = certainty_steps = None
            if needs_box:
                logprob_steps = torch.empty((cap, batch), device=self.device, dtype=torch.float32)
                certainty_steps = torch.empty_like(logprob_steps)
            past = None
            if temperature:
                data = [np.random.default_rng(per_ticket_seed(self.contract['seed'], stream, assignment))
                        .random(cap, dtype=np.float32) for assignment in assignments]
                uniforms = torch.from_numpy(np.stack(data, axis=1).copy()).to(self.device)
            for step in range(cap):
                frame[0] = step
                positions = ((prompt_mask.cumsum(-1)-1).clamp_min(0) if step == 0 else
                             (prompt_tokens + step - 1).unsqueeze(1))
                result = self.model(input_ids=current, attention_mask=mask[:, :prefix + step], position_ids=positions,
                                    past_key_values=past, use_cache=True, **self.logit_options)
                logits = result.logits[:, -1, :].float()
                next_tokens = self._sample_next(logits, temperature, uniforms[step, :, None] if temperature else None)
                live = ~done
                log_normalizer = logits.logsumexp(dim=-1)
                token_logprob = logits.gather(1, next_tokens[:, None]).squeeze(1) - log_normalizer
                logprob_sum += torch.where(live, token_logprob, 0.)
                certainty = log_normalizer - logits.mean(dim=-1) - np.log(logits.shape[-1])
                certainty_sum += torch.where(live, certainty, 0.)
                if needs_box:
                    logprob_steps[step] = token_logprob
                    certainty_steps[step] = certainty
                emitted[:, step] = torch.where(live, next_tokens, pad)
                length += live
                done |= torch.isin(next_tokens, eos)
                if limits is not None:
                    done |= length >= limits
                if step + 1 == prefix_cap:
                    prefix_scores = ((logprob_sum / length.clamp_min(1)).clone(),
                                     (certainty_sum / length.clamp_min(1)).clone())
                past = result.past_key_values
                if bool(done.all()):
                    break
                mask[:, prefix + step] = live
                current = emitted[:, step, None].contiguous()
            lengths, IDs, logprobs, prompt_lengths = (length.tolist(), emitted[:, :step+1].tolist(),
                                                        (logprob_sum / length.clamp_min(1)).tolist(), prompt_tokens.tolist())
            certainty_scores = (certainty_sum / length.clamp_min(1)).tolist()
            prefix_logprobs, prefix_certainties = (
                [value.tolist() for value in prefix_scores] if prefix_scores is not None else (logprobs, certainty_scores))
            if needs_box:
                logprob_steps = logprob_steps[:step+1].cpu().numpy()
                certainty_steps = certainty_steps[:step+1].cpu().numpy()
            del past, result
            rows, positions = [], []
            for j, (slot, q) in enumerate(assignments):
                token_ids = IDs[j][:lengths[j]]
                finish_reason = 'stop' if token_ids[-1] in self.eos_token_ids else 'length'
                text = decode(self.tokenizer, token_ids)
                item = self.split[panel][q]
                custom_score = getattr(self, '_row_score', None)
                answer, correct, reward = custom_score(text, item) if custom_score else Runtime.score(self, text, item)
                sites = {site: emission_site(self.tokenizer, token_ids, text, marker) for site, marker in MARKERS.items()}
                row = {'q': q, 'member': slot, 'answer': answer, 'correct': correct, 'reward': reward, 'text': text,
                             'token_ids': token_ids, 'tokens': len(token_ids), 'prompt_tokens': prompt_lengths[j],
                             'finish_reason': finish_reason, 'mean_logprob': logprobs[j], 'self_certainty': certainty_scores[j],
                             **{f'{key}_step': value for key, value in sites.items()}}
                if prefix_cap is not None:
                    prefix_ids = token_ids[:prefix_cap]
                    prefix_text = decode(self.tokenizer, prefix_ids)
                    row['prefix'] = {'cap': prefix_cap, 'text': prefix_text,
                                     'tokens': len(prefix_ids), 'mean_logprob': prefix_logprobs[j],
                                     'self_certainty': prefix_certainties[j],
                                     'finish_reason': finish_reason if len(token_ids) <= prefix_cap else 'length'}
                if needs_box:
                    windows = [(row, token_ids)]
                    if prefix_cap is not None:
                        windows.append((row['prefix'], prefix_ids))
                    for window, ids in windows:
                        snippet = window['text']
                        onset = boxed_open_step(self.tokenizer, ids, snippet)
                        last = boxed_open_step(self.tokenizer, ids, snippet, last=True)
                        window.update(boxed_marker_count=len(BOX_OPEN.findall(snippet)),
                                      pre_boxed_step=onset, last_boxed_step=last,
                                      pre_boxed_mean_logprob=float(logprob_steps[:onset, j].mean()) if onset else None,
                                      pre_boxed_self_certainty=float(certainty_steps[:onset, j].mean()) if onset else None)
                positions.append(sites)
                rows.append(row)
            features = {}
            for layer, sites in requested.items():
                trace = traces[layer]
                for site in sites:
                    sampled = []
                    if site in BOX_SITES:
                        key = f'l{layer}_{site}'
                        for suffix in ('', f'_at{prefix_cap}') if prefix_cap is not None else ('',):
                            vectors = [boxed_trace(trace[:, j], (row['prefix'] if suffix else row)['pre_boxed_step'], site)
                                       for j, row in enumerate(rows)]
                            features[key + suffix] = torch.stack(vectors).to(torch.float16).cpu().numpy()
                        continue
                    for j, count in enumerate(lengths):
                        if site == 'last':
                            vector = trace[count-1, j]
                        elif site == 'mean':
                            vector = trace[1:count, j].mean(dim=0, dtype=torch.float32) if count > 1 else trace[0, j]
                        else:
                            index = positions[j][site]
                            vector = trace[index, j] if index is not None else torch.full_like(trace[0, j], float('nan'))
                        sampled.append(vector)
                    features[f'l{layer}_{site}'] = torch.stack(sampled).to(torch.float16).cpu().numpy()
        return rows, features
