#!/usr/bin/env python3
"""Freeze source-row IDs and original RandOpt GSM8K prompts from archived Parquet."""

import argparse
import hashlib
import json
from pathlib import Path
import random

import pyarrow.parquet as parquet

from formal_discovery import check_split, prompt_signature


def load(path):
    data = parquet.read_table(path, columns=['prompt', 'reward_model']).to_pylist()
    return [{'source_row_id': i, 'messages': row['prompt'],
             'ground_truth': str(row['reward_model']['ground_truth'])} for i, row in enumerate(data)]


def panel(train_path, test_path, seed):
    train, test = load(train_path), load(test_path)
    if (len(train), len(test)) != (7473, 1319):
        raise ValueError('Expected archived GSM8K train/test row totals')
    def unique(rows, used):
        result = []
        for row in rows:
            key = prompt_signature(row['messages'])
            if key not in used:
                result.append(row)
                used.add(key)
        return result
    test_keys = set()
    test_bank = unique(test, test_keys)
    train_bank = unique(train[:200], test_keys.copy())
    seed_rng = random.Random(seed)
    seed_rng.shuffle(train_bank)
    seed_rng.shuffle(test_bank)
    if len(train_bank) < 184 or len(test_bank) < 256:
        raise ValueError('Insufficient distinct questions in frozen banks')
    output = {'support': train_bank[:120], 'dev': train_bank[120:184], 'test': test_bank[:256],
              'provenance': {'seed': seed, 'train_bank': 'first 200 RandOpt archive rows', 'test_bank': 'official 1319 test rows',
                             'train_sha256': hashlib.sha256(train_path.read_bytes()).hexdigest(),
                             'test_sha256': hashlib.sha256(test_path.read_bytes()).hexdigest(),
                             'row_counts': [len(train), len(test)]}}
    check_split(output, 120, 'gsm8k')
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', required=True, type=Path)
    parser.add_argument('--test', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--seed', default=2861, type=int)
    args = parser.parse_args()
    result = panel(args.train, args.test, args.seed)
    with args.out.open('x') as handle:
        handle.write(json.dumps(result, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
