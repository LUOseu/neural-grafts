#!/usr/bin/env python3
"""Release N=1024 only after a matched, full-cap Multi-LoRA speed measurement."""

import argparse
from pathlib import Path
from statistics import median

from formal_discovery import atomic_json, read_json


def decision(summary):
    paired = {}
    for key, arm in summary['arms'].items():
        if not key.startswith('discovery16x16_') or arm['max_tokens'] != 1024 or arm['requests'] != 256:
            continue
        paired.setdefault(arm['repetition'], {})[arm['width']] = arm
    pairs = [(rows[2], rows[8]) for rows in paired.values() if 2 in rows and 8 in rows]
    if len(pairs) < 2:
        raise ValueError('Two paired width-2/width-8 full-cap receipts are required')
    seconds_gain = median(a['allocated_one_gpu_s'] / b['allocated_one_gpu_s'] for a, b in pairs)
    throughput = median(b['generated_tokens_per_gpu_s'] for _, b in pairs)
    ratios = [b['generated_tokens'] / a['generated_tokens'] for a, b in pairs]
    return {'paired_repetitions': len(pairs), 'gpu_s_speedup_median': seconds_gain, 'width8_tokens_per_gpu_s_median': throughput,
            'width8_over_width2_generated_token_ratios': ratios,
            'gate_passed': seconds_gain >= 3. and throughput >= 1200. and all(.95 <= ratio <= 1.05 for ratio in ratios)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if read_json(args.benchmark / 'status.json')['state'] != 'COMPLETE':
        raise ValueError('Benchmark is still running')
    row = decision(read_json(args.benchmark / 'summary.json'))
    atomic_json(args.out, row)
    if not row['gate_passed']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
