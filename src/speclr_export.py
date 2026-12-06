#!/usr/bin/env python3
"""Export one deterministic adapter from configuration without loading base weights."""

import argparse
import json
from pathlib import Path

from speclr_smoke import draw_spec, save_adapter, target_modules


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--family', choices=('gaussian', 'speclr'), required=True)
    parser.add_argument('--rank', choices=(4, 8), type=int, required=True)
    parser.add_argument('--sign', choices=(-1, 1), type=int, default=1)
    parser.add_argument('--seed', type=int, default=2861)
    parser.add_argument('--rms', type=float, default=.001)
    parser.add_argument('--layer-fraction', type=float, default=.25)
    args = parser.parse_args()
    from accelerate import init_empty_weights
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(str(args.model), local_files_only=True)
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config)
    modules = target_modules(model, args.layer_fraction, torch)
    specs = {name: draw_spec(name, tuple(module.weight.shape), args.rank, args.family, args.seed, args.rms)
             for name, module in modules.items()}
    save_adapter(args.out, args.model, args.rank, specs, args.sign)
    print(json.dumps({'adapter': str(args.out), 'projection_count': len(specs), 'rank': args.rank,
                      'family': args.family, 'seed': args.seed, 'sign': args.sign, 'target_rms': args.rms}))


if __name__ == '__main__':
    main()
