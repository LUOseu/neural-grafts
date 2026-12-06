#!/usr/bin/env python3
"""Fill the static Wave-2 candidate checkpoints while the adaptive card runs Wave 1."""

import argparse
from pathlib import Path

from bks_multibranch_migration import MigrationRuntime, candidates, digest, read_json, scout, wait_json
from phase3_two_wave import TrialConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('source', 'out'):
        parser.add_argument(f'--{field}', required=True, type=Path)
    args = parser.parse_args()
    source, out = args.source, args.out
    manifest = wait_json(out/'contract.json')
    original, split = read_json(source/'contract.json'), read_json(source/'split.json')
    if (manifest['source_contract_sha256'] != digest(source/'contract.json')
            or manifest['split_sha256'] != digest(source/'split.json')):
        raise ValueError('Static precompute inputs differ from the frozen paired study')
    w1, w2, *_ = manifest['wave_sizes']
    seed = manifest['seed']
    config = TrialConfig(seed, w1, w2, original['max_tokens'])
    settings = original | {'seed': seed, 'max_lora_rank': 32 if len(manifest['wave_sizes']) == 3 else 16,
                           'adapter_dir': str(out.resolve()/'adapters')}
    runtime = MigrationRuntime(settings, split)
    scout(runtime, split, config, out, 'static_w2', (), candidates(sum(manifest['wave_sizes']), seed)[w1:w1+w2])
    print('STATIC_WAVE2_PREFILL_DONE', flush=True)


if __name__ == '__main__':
    main()
