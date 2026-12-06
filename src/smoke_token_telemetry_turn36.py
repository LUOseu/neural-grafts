#!/usr/bin/env python3
"""Tiny same-3090, dev-only validity check of Turn36 top-token logprobs."""

import argparse
from pathlib import Path

from collect_token_telemetry_turn35 import PANELS, execute
from formal_discovery import atomic_json, digest, read_json
from level5_locked_native import SETTINGS
from level5_wave_benchmark import Engine, assignments
from native_online_certainty import GPU_UUID, guard_gpu, pair_receipts
from token_telemetry_turn36 import NativeTokenTelemetry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('model', 'dev', 'out'):
        parser.add_argument(f'--{key}', required=True, type=Path)
    args = parser.parse_args()
    import torch

    guard_gpu(torch)
    if digest(args.dev) != PANELS['dev'][0]:
        raise ValueError('Expected the unchanged standalone MATH dev manifest')
    source = read_json(args.dev)
    if set(source) != {'dev', 'provenance'}:
        raise ValueError('Refusing to read a manifest with other data panels')
    output = args.out
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / 'status.json', {'status': 'LOADING'})
    engine = Engine(argparse.Namespace(**(SETTINGS | {'model': args.model, 'limit': 128})), source['dev'][:2])
    expected = assignments(range(2), 0, 2)
    native, _, _ = engine.run(expected)
    observed = {}
    for k in (4, 0):
        measured = execute(engine, NativeTokenTelemetry(engine, k), expected, reference_steps=8)
        paired = pair_receipts(native, measured['rows'])
        if any(v for key, v in paired.items() if key != 'tickets'):
            raise ValueError(f'Turn36 top-{k} instrumentation changed native sampling: {paired}')
        for row in measured['rows']:
            ids, scores = row['raw_top_token_ids'], row['raw_top_logprobs_fp32']
            if len(ids) != row['tokens'] or len(scores) != len(ids) or any(
                    len(top_ids) != k or len(logprobs) != k for top_ids, logprobs in zip(ids, scores)):
                raise ValueError(f'Turn36 expected a top-{k} score for each committed token')
        path = output / f'top{k}.json'
        atomic_json(path, measured)
        observed[str(k)] = {'identity': paired, 'audit': measured['audit'], 'receipt_sha256': digest(path)}
    atomic_json(output / 'summary.json', {'status': 'COMPLETE', 'gpu_uuid': GPU_UUID, 'settings': engine.metadata,
                 'dev_manifest_sha256': digest(args.dev),
                 'sidecar_sha256': digest(Path(__file__).with_name('token_telemetry_turn36.py')),
                 'unchanged_kernel_sha256': digest(Path(__file__).with_name('token_telemetry_kernel_turn35.py')),
                 'observations': observed})
    atomic_json(output / 'status.json', {'status': 'COMPLETE'})


if __name__ == '__main__':
    main()
