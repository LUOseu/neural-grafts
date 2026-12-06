"""No-mutation full-vocab token telemetry for the installed vLLM V0 sampler."""

from collections import defaultdict
from contextlib import contextmanager
import math

import numpy as np

from contrastive_runtime import boxed_open_step, decode
from native_online_certainty import trim_uncommitted


def summarize_trace(values, top_ids, onset):
    if (values.ndim != 2 or values.shape[1] != 3 or not len(values) or not np.isfinite(values).all()
            or top_ids.ndim != 2 or len(top_ids) != len(values)
            or onset is not None and not 0 <= onset < len(values)):
        raise ValueError('Incomplete or nonfinite committed token telemetry')
    return {'entropy_trace_fp32': values[:, 0].tolist(), 'certainty_trace_fp32': values[:, 1].tolist(),
            'chosen_raw_logprob_trace_fp32': values[:, 2].tolist(), 'raw_top_token_ids': top_ids.tolist(),
            'pre_boxed_step': onset, 'pre_boxed_self_certainty': float(values[:onset, 1].mean()) if onset else None}


class NativeTokenTelemetry:
    """Attach to a single native LLM without changing the sampler or its RNG."""

    def __init__(self, engine, top_k=2):
        import torch
        from token_telemetry_kernel_turn35 import project

        if top_k not in (0, 2, 4):
            raise ValueError('Expected top_k to be 0, 2 or 4')
        self.torch, self.project, self.top_k = torch, project, top_k
        self.native = engine.engine
        bound = self.native.llm_engine
        if len(bound.scheduler) != 1:
            raise ValueError('Telemetry requires a single native V0 scheduler')
        self.sampler = bound.model_executor.driver_worker.model_runner.sampler
        self.scheduler = bound.scheduler[0]
        self.tokenizer = self.native.get_tokenizer()

    @contextmanager
    def record(self, reference_steps=0):
        self.requests, self.tape, self.references = {}, [], []
        self.outputs, self.vocab_size = None, None
        sampler, add, generate = self.sampler.forward, self.scheduler.add_seq_group, self.native.generate
        torch = self.torch

        def add_group(group):
            seqs = group.get_seqs()
            if len(seqs) != 1 or group.request_id in self.requests:
                raise ValueError('Telemetry requires one native sequence per request')
            self.requests[group.request_id] = seqs[0].seq_id
            return add(group)

        def sample(logits, sampling_metadata):
            geometry = sorted((index, seq) for group in sampling_metadata.seq_groups
                              for index, seq in zip(group.sample_indices, group.seq_ids))
            if not geometry:
                return sampler(logits, sampling_metadata)
            if [index for index, _ in geometry] != list(range(logits.shape[0])):
                raise ValueError('Exact raw telemetry requires one logit row for each sampled sequence')
            if self.vocab_size is None:
                self.vocab_size = logits.shape[1]
            if self.vocab_size != logits.shape[1]:
                raise ValueError('Vocabulary width changed during native sampling')
            raw = logits if logits.dtype in (torch.bfloat16, torch.float16) else logits.clone()
            values, top = self.project(raw, self.top_k)
            check = None
            if len(self.references) < reference_steps:
                fp32 = raw.float()
                lp = fp32.log_softmax(dim=-1)
                reference = torch.stack((-(lp.exp() * lp).sum(dim=-1),
                                          -lp.mean(dim=-1) - math.log(raw.shape[-1])), dim=1)
                check = (lp, reference, fp32)
            output = sampler(logits, sampling_metadata)
            token_map = {s.parent_seq_id: s.output_token for group in output for s in group.samples}
            seqs = [seq for _, seq in geometry]
            if token_map.keys() != set(seqs):
                raise ValueError('Sampler output cannot be joined to raw telemetry rows')
            committed = [token_map[seq] for seq in seqs]
            chosen = torch.tensor(committed, dtype=torch.long).to(raw.device, non_blocking=True).unsqueeze(1)
            actual = torch.cat((values[:, :2], raw.gather(1, chosen).float() - values[:, 2:]), dim=1)
            if check is not None:
                lp, ref, fp32 = check
                reference = torch.cat((ref, lp.gather(1, chosen)), dim=1)
                if self.top_k:
                    expected = torch.argsort(fp32, dim=-1, stable=True, descending=True)[:, :self.top_k]
                    top_mismatch = (top != expected).any(dim=-1)
                else:
                    top_mismatch = torch.zeros(len(seqs), dtype=torch.bool, device=raw.device)
                self.references.append(((actual - reference).abs(), top_mismatch))
            self.tape.append((seqs, committed, actual, top))
            return output

        def save_outputs(*args, **kwargs):
            if self.outputs is not None:
                raise ValueError('Open a fresh telemetry recording for each native generate call')
            self.outputs = generate(*args, **kwargs)
            return self.outputs

        self.sampler.forward, self.scheduler.add_seq_group, self.native.generate = sample, add_group, save_outputs
        try:
            yield
        finally:
            self.sampler.forward, self.scheduler.add_seq_group, self.native.generate = sampler, add, generate

    def reconstruct(self, rows):
        if self.outputs is None or not self.tape or len(self.outputs) != len(rows):
            raise ValueError('Native output and its raw telemetry disagree')
        values = self.torch.cat([item[2] for item in self.tape]).cpu().numpy()
        top = (self.torch.cat([item[3] for item in self.tape]).cpu().numpy() if self.top_k
               else np.empty((len(values), 0), dtype=np.int32))
        offsets, token_ids = defaultdict(list), defaultdict(list)
        start = 0
        for seqs, ids, _, _ in self.tape:
            for index, (seq, token) in enumerate(zip(seqs, ids), start):
                token_ids[seq].append(token)
                offsets[seq].append(index)
            start += len(seqs)
        discarded = 0
        for output, row in zip(self.outputs, rows):
            seq = self.requests[output.request_id]
            if list(output.outputs[0].token_ids) != row['token_ids']:
                raise ValueError('Request outputs are not in the receipt row order')
            selected, count = trim_uncommitted(token_ids[seq], row['token_ids'], offsets[seq],
                                               row.get('finish_reason', output.outputs[0].finish_reason))
            discarded += count
            text = decode(self.tokenizer, row['token_ids'])
            onset = boxed_open_step(self.tokenizer, row['token_ids'], text)
            row.update(summarize_trace(values[selected], top[selected], onset) |
                       {'prompt_token_ids': list(output.prompt_token_ids),
                        'decoded_text_exact_match': text == output.outputs[0].text,
                        'discarded_async_post_stop_steps': count})
        audit = None
        if self.references:
            errors = self.torch.cat([item[0] for item in self.references]).cpu().numpy()
            top_errors = int(self.torch.cat([item[1] for item in self.references]).sum().item())
            limits = errors.max(axis=0)
            audit = {'same_gpu_token_rows': len(errors), 'max_abs_entropy': float(limits[0]),
                     'max_abs_certainty': float(limits[1]), 'max_abs_chosen_raw_logprob': float(limits[2]),
                     'top_id_mismatch_rows': top_errors}
            if not np.isfinite(errors).all() or (limits > .0001).any() or top_errors:
                raise ValueError(f'Raw-logit telemetry failed the PyTorch reference: {audit}')
        self.tape.clear()
        return {'vocab_size': self.vocab_size, 'formula_audit': audit, 'raw_sampled_rows': len(values),
                'captured_decode_tokens': len(values) - discarded, 'discarded_async_post_stop_steps': discarded,
                'pre_boxed_missing': sum(r['pre_boxed_step'] in (None, 0) for r in rows),
                'text_exact_decode_mismatch': sum(not r['decoded_text_exact_match'] for r in rows)}
