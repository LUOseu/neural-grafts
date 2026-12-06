#!/usr/bin/env python3
"""Measure the old separate readout on the exact same dev K4 token IDs."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from formal_discovery import atomic_json, digest, read_json
from level5_locked_native import MODEL_CONFIG_SHA256
from level5_locked_readout import score_exact_ids
from native_online_certainty import GPU_UUID, guard_gpu, pair_receipts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--dev-export', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

    guard_gpu(torch)
    out = args.out
    checkpoint = read_json(out / 'contract.json')
    dev = read_json(args.dev_export)
    if (set(dev) != {'dev'} or len(dev['dev']) != 64 or
            digest(args.model / 'config.json') != MODEL_CONFIG_SHA256
            or checkpoint['dev_only_sha256'] != digest(args.dev_export)
            or not (out / 'summary.json').is_file()):
        raise ValueError('Require completed same-checkpoint dev-only native and online rows')
    saved_native = read_json(out / 'dev_native_k4.json')
    saved_live = read_json(out / 'dev_online_k4.json')
    native, live = saved_native['rows'], saved_live['rows']
    paired = pair_receipts(native, live)
    if paired['tickets'] != 256 or paired['token_mismatch_tickets']:
        raise ValueError('HF score comparison requires the same raw dev ticket IDs')
    atomic_json(out / 'hf_status.json', {'state': 'LOADING'})
    t0 = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map={'': 'cuda'},
                                               attn_implementation='sdpa', local_files_only=True).eval()
    model.requires_grad_(False)
    torch.cuda.synchronize()
    load = perf_counter() - t0
    prompts = [list(tokenizer.apply_chat_template(q['messages'], tokenize=True, add_generation_prompt=True))
               for q in dev['dev']]
    if [len(prompts[row['q']]) for row in native] != [row['prompt_tokens'] for row in native]:
        raise ValueError('Teacher-forced prompt IDs do not agree with native prompt lengths')
    rows = []
    t0 = perf_counter()
    for q in range(64):
        candidates = native[q * 4:(q + 1) * 4]
        scores = score_exact_ids(prompts, sorted(candidates, key=lambda row: row['tokens']), model, tokenizer, torch)
        rows.extend(sorted(scores, key=lambda row: row['slot']))
    torch.cuda.synchronize()
    reader = perf_counter() - t0
    if [(r['q'], r['slot'], r['tokens']) for r in rows] != [(r['q'], r['slot'], r['tokens']) for r in live]:
        raise ValueError('HF score reader and live token stream differ')
    errors = {}
    for key in ('pre_boxed_self_certainty', 'full_self_certainty'):
        differences = [abs(a[key] - b[key]) for a, b in zip(rows, live) if a[key] is not None and b[key] is not None]
        errors[key] = {'paired_finite': len(differences), 'mean_abs': float(np.mean(differences)),
                       'max_abs': max(differences), 'p95_abs': float(np.quantile(differences, .95))}
    native_wall, live_wall = saved_native['wall_s'], saved_live['wall_s']
    totals = {'native_generation_gpu_h': native_wall / 3600., 'posthoc_reader_gpu_h': reader / 3600.,
              'native_plus_warm_posthoc_gpu_h': (native_wall + reader) / 3600.,
              'native_plus_cold_posthoc_gpu_h': (native_wall + reader + load) / 3600.,
              'exact_online_gpu_h': live_wall / 3600.,
              'online_relative_warm_posthoc_total': live_wall / (native_wall + reader)}
    atomic_json(out / 'hf_reference.json', {'state': 'COMPLETE', 'physical_gpu_uuid': GPU_UUID, 'tickets': len(rows),
                'source_hashes': {name: digest(out / name) for name in ('dev_native_k4.json', 'dev_online_k4.json', 'contract.json')},
                'hf_formula_source_sha256': digest(Path(__file__).with_name('level5_locked_readout.py')),
                'source_input_scope': 'same saved native generated IDs; chat template reconstructed and native prompt lengths rechecked',
                'hf_gpu_load_wall_s': load, 'hf_reader_wall_s': reader, 'cross_backend_errors': errors,
                'first_box_marker_mismatch': sum(a['pre_boxed_step'] != b['pre_boxed_step'] for a,b in zip(rows,live)),
                'hf_native_text_decode_mismatch': sum(not row['decoded_text_exact_match'] for row in rows),
                'accounting': totals, 'rows': rows})
    atomic_json(out / 'hf_status.json', {'state': 'COMPLETE'})


if __name__ == '__main__':
    main()
