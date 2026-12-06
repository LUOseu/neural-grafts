#!/usr/bin/env python3
"""Derive isolated GSM8K train-only panels and retain official and exact decimal scores."""

import argparse
from decimal import Decimal
from functools import lru_cache
import hashlib
import importlib.util
import json
from pathlib import Path
import re

from formal_discovery import atomic_json, digest, prompt_signature, read_json


HERE = Path(__file__).resolve().parent
OFFICIAL_SHA = '5cdb3799601042e855f9a75b155ea9cec505b3c8f14c82df78616019783f22ed'
NUMBER = re.compile(r'-?(?:(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]*)?|\.[0-9]+)')


def prefix_only(path):
    prefix = bytearray()
    # FileIO is unbuffered. The next byte after the test header is never read.
    with path.open('rb', buffering=0) as stream:
        for line in stream:
            if line.strip() == b'"test": [':
                break
            prefix.extend(line)
        else:
            raise ValueError('Expected a test header after the Phase23 support/dev prefix')
    value = json.loads(bytes(prefix).rstrip().removesuffix(b',') + b'\n}')
    if list(value) != ['support', 'dev']:
        raise ValueError('Phase23 split prefix must be exactly support followed by dev')
    return value, hashlib.sha256(prefix).hexdigest()


def numeric_answer(value):
    value = str(value).strip() if value is not None else ''
    return Decimal(value.replace(',', '')) if NUMBER.fullmatch(value) else None


def canonical(value):
    if value is None:
        return ''
    if not value:
        return '0'
    text = format(value, 'f')
    return text.rstrip('0').rstrip('.') if '.' in text else text


@lru_cache(maxsize=1)
def official_scorer(path):
    if digest(path) != OFFICIAL_SHA:
        raise ValueError('Expected exact archived official GSM8K scorer')
    spec = importlib.util.spec_from_file_location('turn44_official_gsm8k_scorer', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def grade(scorer, text, row):
    truth = row['ground_truth']
    strict = scorer.extract_solution(text, 'strict')
    extracted = strict if strict is not None else scorer.extract_solution(text, 'flexible')
    answer, want = canonical(numeric_answer(extracted)), canonical(numeric_answer(truth))
    if not want:
        raise ValueError('GSM8K needs a valid exact decimal ground truth')
    return {'answer': answer, 'correct': bool(answer and answer == want),
            'strict_answer': strict or '', 'strict_correct': bool(scorer.compute_score(text,truth,'strict'))}


def validate_rows(rows, panel):
    if len(rows) != (120 if panel == 'support' else 64):
        raise ValueError('Wrong isolated GSM8K panel cardinality')
    ids = set()
    prompts = set()
    for row in rows:
        match = re.fullmatch(r'train:(\d+)', row.get('source_row_id', ''))
        if (not match or int(match[1]) >= 200 or row['source_row_id'] in ids
                or set(row) != {'source_row_id','messages','ground_truth'}
                or not row['messages'] or not canonical(numeric_answer(row['ground_truth']))):
            raise ValueError('Expected the Phase23 archived train-only rows')
        sig = prompt_signature(row['messages'])
        if sig in prompts:
            raise ValueError('Duplicate GSM8K prompt')
        prompts.add(sig)
        ids.add(row['source_row_id'])
    return ids, prompts


def derive(source, builder, out):
    panels, prefix_sha = prefix_only(source)
    seats = {}
    for name, rows in panels.items():
        for row in rows:
            if type(row['source_row_id']) is not int:
                raise ValueError('Original Phase23 train IDs must be integer archive rows')
            row['source_row_id'] = f'train:{row["source_row_id"]}'
        seats[name] = validate_rows(rows,name)
    if seats['support'][0] & seats['dev'][0] or seats['support'][1] & seats['dev'][1]:
        raise ValueError('GSM8K support/dev overlap by source identity or prompt signature')
    provenance = {
        'source_file': source.name, 'source_prefix_sha256': prefix_sha,
        'original_constructor': builder.name, 'constructor_sha256': digest(builder),
        'source_namespace': 'archived RandOpt official GSM8K train row indices 0..199',
        'locked_namespace': 'official GSM8K test partition, distinct row namespace',
        'cross_split_prompt_dedup_basis': 'trusted Phase23 constructor excluded all official test prompt signatures before choosing support/dev',
        'sealed_test_payload_read': False,
        'support_dev_id_overlap': 0, 'support_dev_prompt_overlap': 0,
        'official_strict_scorer_sha256': OFFICIAL_SHA,
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in panels.items():
        dst = out / f'gsm8k_{name}{len(rows)}.json'
        value = {name: rows, 'provenance': provenance}
        if dst.exists() and read_json(dst) != value:
            raise ValueError(f'Refusing to alter isolated frozen manifest: {dst}')
        if not dst.exists():
            atomic_json(dst, value)
    return {**provenance,
            'support_sha256': digest(out / 'gsm8k_support120.json'),
            'dev_sha256': digest(out / 'gsm8k_dev64.json'),
            'support_ids': sorted(seats['support'][0]), 'dev_ids': sorted(seats['dev'][0])}


def load_panel(path, expected_sha, task, group='support'):
    if task != 'gsm8k' or group not in ('support','dev') or digest(path) != expected_sha:
        raise ValueError('Frozen isolated GSM8K panel hash mismatch')
    data = read_json(path)
    if set(data) != {group,'provenance'} or data['provenance']['sealed_test_payload_read'] is not False:
        raise ValueError('GSM8K runner may only receive its isolated manifest')
    rows = data[group]
    validate_rows(rows,group)
    return rows


def make_prompt(row):
    return row['messages']


def build_reward(task, archive=None, official=None):
    if task != 'gsm8k':
        raise ValueError('Unexpected task for GSM8K reward')
    scorer = official_scorer(Path(official) if official else HERE/'turn44_official_gsm8k.py')
    return lambda text, row, reason: int(reason != 'length' and grade(scorer,text,row)['correct'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-prefix',type=Path,default=HERE/'phase23_gsm8k_split_seed2861.json')
    p.add_argument('--constructor',type=Path,default=HERE/'phase23_gsm8k_split.py')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--scorer',type=Path,default=HERE/'official_baseline_checkouts/RandOpt/utils/reward_score/gsm8k.py')
    a = p.parse_args()
    official_scorer(a.scorer)
    receipt = derive(a.source_prefix,a.constructor,a.out)
    atomic_json(a.out/'provenance.json',receipt)
    print(json.dumps({k:v for k,v in receipt.items() if not k.endswith('_ids')}))
