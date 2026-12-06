#!/usr/bin/env python3
"""Dev-only paired vLLM V0 measurement of live untempered pre-box certainty."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
import importlib.metadata
import math
import os
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from contrastive_runtime import boxed_open_step, decode
from formal_discovery import atomic_json, digest, read_json
from level5_locked_native import MODEL_CONFIG_SHA256, SETTINGS, VLLM
from level5_wave_benchmark import Engine, _metrics, assignments

GPU_INDEX = 3
GPU_UUID = 'GPU-c2315efa-1eda-22b3-3fea-3afe285fa62a'


def capture_scores(values, onset):
    if not values or any(not math.isfinite(value) for value in values) or onset is not None and not 0 <= onset < len(values):
        raise ValueError('Incomplete or nonfinite certainty trace or invalid box marker')
    return {'pre_boxed_step': onset, 'pre_boxed_self_certainty': float(np.mean(values[:onset])) if onset else None,
            'full_self_certainty': float(np.mean(values))}


def trim_uncommitted(observed, committed, scores, finish_reason):
    """V0 asynchronous output processing may sample one token beyond retirement."""
    n = len(committed)
    discarded = len(observed) - n
    if (len(scores) != len(observed) or observed[:n] != committed
            or discarded not in (0, 1) or discarded and finish_reason not in ('stop', 'length')):
        prefix = next((i for i, (a, b) in enumerate(zip(observed, committed)) if a != b),
                      min(len(observed), n))
        raise ValueError(f'Raw sampler tokens disagree. Observed {len(observed)}, committed {n}, shared prefix {prefix}; '
                         f'native finish {finish_reason}')
    return scores[:n], discarded


def pair_receipts(native, observed):
    field = lambda row: (row['q'], row['slot'], row['seed'])
    if [field(r) for r in native] != [field(r) for r in observed]:
        raise ValueError('Paired native and online coordinate or seed mismatch')
    return {'tickets': len(native),
            'token_mismatch_tickets': sum(a['token_ids'] != b['token_ids'] for a,b in zip(native, observed)),
            'normalized_answer_mismatch_tickets': sum(a['answer'] != b['answer'] for a,b in zip(native, observed)),
            'correctness_mismatch_tickets': sum(a['correct'] != b['correct'] for a,b in zip(native, observed))}


class NativeCertainty:
    def __init__(self, engine, torch, kernel):
        self.engine, self.torch, self.kernel = engine, torch, kernel
        bound = engine.engine.llm_engine
        self.sampler = bound.model_executor.driver_worker.model_runner.sampler
        self.scheduler = bound.scheduler[0]
        self.outputs = None
        self.tokenizer = engine.engine.get_tokenizer()

    @contextmanager
    def record(self, reference_steps):
        self.requests = {}
        self.tape = []
        self.refs = []
        self.outputs = None
        self.vocab_size = None
        sampler = self.sampler.forward
        scheduler = self.scheduler.add_seq_group
        generate = self.engine.engine.generate

        def add_request(group):
            seqs = group.get_seqs()
            if len(seqs) != 1 or group.request_id in self.requests:
                raise ValueError('Only one native sequence per unique request is supported')
            self.requests[group.request_id] = seqs[0].seq_id
            return scheduler(group)

        def capture(logits, sampling_metadata):
            groups = sampling_metadata.seq_groups
            geometry = [(index, seq) for group in groups
                        for index, seq in zip(group.sample_indices, group.seq_ids)]
            if not geometry:
                return sampler(logits, sampling_metadata)
            geometry.sort()
            if [pair[0] for pair in geometry] != list(range(logits.shape[0])):
                raise ValueError('Raw sampler rows do not match untempered one-token sequence map')
            if self.vocab_size is None:
                self.vocab_size = logits.shape[1]
            if self.vocab_size != logits.shape[1]:
                raise ValueError('Vocabulary width changed during generation')
            cert = self.kernel(logits)
            if len(self.refs) < reference_steps:
                raw = logits.float()
                reference = raw.logsumexp(dim=-1) - raw.mean(dim=-1) - math.log(raw.shape[-1])
                from_logsoftmax = -raw.log_softmax(dim=-1).mean(dim=-1) - math.log(raw.shape[-1])
                self.refs.append((cert - reference, cert - from_logsoftmax))
            output = sampler(logits, sampling_metadata)
            tokens = {sample.parent_seq_id: sample.output_token for result in output for sample in result.samples}
            seq_ids = [pair[1] for pair in geometry]
            if tokens.keys() != set(seq_ids):
                raise ValueError('Native sampler tokens do not match the captured raw logits rows')
            self.tape.append((seq_ids, [tokens[seq] for seq in seq_ids], cert))
            return output

        def store_outputs(*args, **kwargs):
            outputs = generate(*args, **kwargs)
            self.outputs = outputs
            return outputs

        self.sampler.forward, self.scheduler.add_seq_group, self.engine.engine.generate = capture, add_request, store_outputs
        try:
            yield
        finally:
            self.sampler.forward, self.scheduler.add_seq_group, self.engine.engine.generate = sampler, scheduler, generate

    def reconstruct(self, rows):
        if self.outputs is None or not self.tape or len(self.outputs) != len(rows):
            raise ValueError('Expected a complete native completion bank')
        traced_ids, scores = defaultdict(list), defaultdict(list)
        readings = self.torch.cat([val for _, _, val in self.tape]).cpu().tolist()
        start = 0
        for seq_ids, token_ids, _ in self.tape:
            for i, (seq, token) in enumerate(zip(seq_ids, token_ids), start):
                traced_ids[seq].append(token)
                scores[seq].append(readings[i])
            start += len(seq_ids)
        uncommitted = 0
        for out, row in zip(self.outputs, rows):
            seq = self.requests[out.request_id]
            stream, discarded = trim_uncommitted(traced_ids[seq], row['token_ids'], scores[seq], row['finish_reason'])
            uncommitted += discarded
            completed_text = decode(self.tokenizer, row['token_ids'])
            onset = boxed_open_step(self.tokenizer, row['token_ids'], completed_text)
            row.update(capture_scores(stream, onset) | {'decoded_text_exact_match': completed_text == row['text'],
                       'certainty_trace_fp32': stream, 'discarded_async_post_stop_steps': discarded})
        comparison = None
        if self.refs:
            deviations = [self.torch.cat([item[i] for item in self.refs]).abs().cpu().numpy() for i in range(2)]
            comparison = {'same_gpu_token_rows': len(deviations[0]),
                          'max_abs_vs_torch_logsumexp_mean': float(deviations[0].max()),
                          'max_abs_vs_torch_float32_logsoftmax_mean': float(deviations[1].max())}
            if max(deviations[0].max(), deviations[1].max()) > .0001:
                raise ValueError('Native reduction departed from the PyTorch full-vocab reference')
        self.tape.clear()
        return {'vocab_size': self.vocab_size, 'formula_audit': comparison,
                'captured_decode_tokens': len(readings) - uncommitted,
                'raw_sampled_rows': len(readings), 'discarded_async_post_stop_steps': uncommitted,
                'text_exact_decode_mismatch': sum(not r['decoded_text_exact_match'] for r in rows),
                'pre_boxed_missing': sum(r['pre_boxed_self_certainty'] is None for r in rows)}


def run_arm(engine, hook, wanted, name, out, reference_steps=0):
    torch = hook.torch
    torch.cuda.synchronize()
    begin = perf_counter()
    if name == 'online':
        with hook.record(reference_steps):
            rows, engine_wall, _ = engine.run(wanted)
        evidence = hook.reconstruct(rows)
    elif name == 'native':
        rows, engine_wall, _ = engine.run(wanted)
        evidence = {}
    else:
        raise ValueError(f'Unknown benchmark mode {name}')
    torch.cuda.synchronize()
    wall = perf_counter() - begin
    _, votes = _metrics(rows, len({q for _, q in wanted}))
    receipt = {'mode': name, 'rows': rows, 'accuracy': votes, 'evidence': evidence,
               'wall_s': wall, 'one_card_gpu_h': wall / 3600.,
               'engine_generate_wall_s': engine_wall, 'generated_tokens': sum(r['tokens'] for r in rows)}
    atomic_json(out, receipt)
    return receipt


def guard_gpu(torch):
    inventory = subprocess.check_output(['nvidia-smi', f'--id={GPU_INDEX}', '--query-gpu=uuid,memory.used',
                                         '--format=csv,noheader,nounits'], text=True)
    uuid, used = [word.strip() for word in inventory.split(',')]
    if (os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPU_INDEX) or uuid != GPU_UUID or int(used) >= 500
            or torch.cuda.device_count() != 1 or f'GPU-{torch.cuda.get_device_properties(0).uuid}' != GPU_UUID):
        raise ValueError(f'Expected idle exclusive GPU{GPU_INDEX} with physical UUID {GPU_UUID}')


def benchmark(args):
    import torch
    from native_online_certainty_kernel import read_full_vocabulary

    guard_gpu(torch)
    if importlib.metadata.version('vllm') != VLLM or digest(args.model / 'config.json') != MODEL_CONFIG_SHA256:
        raise ValueError('Expected the pinned Qwen checkpoint and matching vLLM version')
    source = read_json(args.dev_export)
    questions = source['dev']
    if set(source) != {'dev'} or len(questions) != 64 or len({q['source_row_id'] for q in questions}) != 64:
        raise ValueError('Expected an isolated, unique 64-question dev-only export')
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'contract.json').exists():
        raise ValueError('Refusing to change a completed or incomplete measurement contract')
    config = SETTINGS | {'model': args.model}
    atomic_json(out / 'contract.json', {'questions': [q['source_row_id'] for q in questions],
                 'dev_only_sha256': digest(args.dev_export), 'base_settings': SETTINGS, 'gpu_uuid': GPU_UUID,
                 'formula': 'logsumexp(float32 logits) - mean(float32 logits) - log(vocab), before sampler transforms',
                 'triton_source_sha256': digest(Path(__file__).with_name('native_online_certainty_kernel.py')),
                 'runner_sha256': digest(__file__), 'model_config_sha256': MODEL_CONFIG_SHA256})
    atomic_json(out / 'status.json', {'state': 'LOADING'})
    engine = Engine(argparse.Namespace(**config), questions)
    hook = NativeCertainty(engine, torch, read_full_vocabulary)
    atomic_json(out / 'status.json', {'state': 'SMOKE', 'engine_init_s': engine.initialization_wall_s})
    engine.args.limit = 256
    small = assignments(range(4), 0, 2)
    native = run_arm(engine, hook, small, 'native', out / 'smoke_native.json')
    online = run_arm(engine, hook, small, 'online', out / 'smoke_online.json', reference_steps=24)
    parity = pair_receipts(native['rows'], online['rows'])
    atomic_json(out / 'smoke_audit.json', {'parity': parity, 'score_reference': online['evidence'],
                                          'native_s': native['wall_s'], 'online_s': online['wall_s']})
    if any(parity[k] for k in ('token_mismatch_tickets','normalized_answer_mismatch_tickets','correctness_mismatch_tickets')):
        raise ValueError('Online capture changed seeded smoke trajectories')
    if args.smoke_only:
        atomic_json(out / 'status.json', {'state': 'COMPLETE_SMOKE'})
        return
    engine.args.limit = SETTINGS['limit']
    measured = {}
    big = assignments(range(64), 0, 4)
    for mode in ('native', 'online'):
        atomic_json(out / 'status.json', {'state': f'TIMED_{mode.upper()}'})
        measured[mode] = run_arm(engine, hook, big, mode, out / f'dev_{mode}_k4.json')
    native, online = measured['native'], measured['online']
    paired = pair_receipts(native['rows'], online['rows'])
    atomic_json(out / 'summary.json', {'status': 'COMPLETE', 'pairing': paired, 'model': str(args.model),
                 'engine': engine.metadata, 'engine_init_s': engine.initialization_wall_s,
                 'arm': {key: {k: v for k,v in result.items() if k != 'rows'} for key,result in measured.items()},
                 'warm_online_over_native_wall': online['wall_s'] / native['wall_s'],
                 'elapsed_gpu_hours_increment': online['one_card_gpu_h'] - native['one_card_gpu_h'],
                 'input_hashes': {p.name: digest(p) for p in out.glob('*.json') if p.name != 'status.json'}})
    atomic_json(out / 'status.json', {'state': 'COMPLETE'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--dev-export', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--smoke-only', action='store_true')
    benchmark(parser.parse_args())


if __name__ == '__main__':
    main()
