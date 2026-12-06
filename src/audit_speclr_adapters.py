#!/usr/bin/env python3
"""Measure exported adapter norms using rank-dimensional Gram matrices."""

import argparse
import json
from pathlib import Path

import numpy as np


def audit(directory):
    from safetensors.numpy import load_file

    cfg = json.loads((directory / 'adapter_config.json').read_text())
    weights = load_file(str(directory / 'adapter_model.safetensors'))
    records = []
    for name in sorted(k for k in weights if k.endswith('.lora_A.weight')):
        down = weights[name].T.astype(np.float64)
        up = weights[name.removesuffix('.lora_A.weight') + '.lora_B.weight'].astype(np.float64)
        aa = np.einsum('ik,ij->kj', down, down, optimize=False)
        bb = np.einsum('ik,ij->kj', up, up, optimize=False)
        r = np.linalg.cholesky(aa)
        squares = np.linalg.eigvalsh(r.T @ bb @ r)
        multiplier = cfg['lora_alpha'] / cfg['r']
        rms = float(np.sqrt(np.sum(squares) / (up.shape[0] * down.shape[0]))) * multiplier
        singular = np.sqrt(np.maximum(squares, 0.0)) * multiplier
        records.append({'projection': name.removesuffix('.lora_A.weight'), 'rms': rms,
                        'smallest_nonzero_sv': float(singular[0]), 'largest_sv': float(singular[-1])})
    if not records:
        raise ValueError(f'No LoRA tensors in {directory}')
    return {'adapter': str(directory), 'rank': cfg['r'], 'projections': len(records),
            'rms_min': min(r['rms'] for r in records), 'rms_max': max(r['rms'] for r in records),
            'maximum_condition_number': max(r['largest_sv']/r['smallest_nonzero_sv'] for r in records), 'details': records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    values = [audit(path.parent) for path in sorted(args.root.glob('*/adapter_config.json'))]
    print(json.dumps(values, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
