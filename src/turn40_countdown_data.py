#!/usr/bin/env python3
"""Isolated Countdown support manifest and exact-author binary GRPO reward."""

import argparse
from functools import cache
import json
import os
from pathlib import Path

from audit_turn38_countdown import official_scoring
from audit_turn39_countdown import ARCHIVE, REWARD, SOURCE
from formal_discovery import atomic_json, digest, read_json
from turn38_countdown import ARCHIVE_HANDLER_SHA, ARCHIVE_REWARD_SHA, OFFICIAL_REWARD_SHA, scoring
from turn39_countdown import DEV_SHA, HERE, SUPPORT_SHA


OUTPUT = HERE / 'gpu_runs/method_sprint/turn40_countdown_source'


def support_only(path):
    """Stop at the first array's closing delimiter and never parse another partition."""
    with path.open() as stream:
        if stream.readline().strip() != '{' or stream.readline().rstrip() != '  "support": [':
            raise ValueError('The archival support array must be the first key in the frozen pretty-printed format')
        body = []
        for line in stream:
            if line.rstrip() == '  ],':
                return json.loads('[\n' + ''.join(body) + ']')
            body.append(line)
    raise ValueError('Missing support-only array boundary')


@cache
def judges():
    archive = Path(os.environ.get('THRIFT_COUNTDOWN_ARCHIVE_JUDGE', str(ARCHIVE)))
    official = Path(os.environ.get('THRIFT_COUNTDOWN_OFFICIAL_REWARD', str(REWARD)))
    prompt, grade = scoring(archive, official)
    return prompt, grade, official_scoring(official)


def make_prompt(row):
    return judges()[0](row)


def reward(text, row):
    return float(judges()[2].is_answer_correct(text, row))


def prepare(split, old_support, old_dev, output):
    if digest(old_support) != SUPPORT_SHA or digest(old_dev) != DEV_SHA:
        raise ValueError('Source IDs and dev bank must be the isolated Turn38 archives')
    support = support_only(split)
    retained = read_json(old_support)
    dev = read_json(old_dev)['dev']
    ids = [q['source_row_id'] for q in support]
    by_id = {q['source_row_id']:q for q in support}
    board = lambda q:(tuple(sorted(q['numbers'])), q['target'])
    if (len(support) != 120 or ids != retained['support_source_ids'] or len(by_id) != 120
            or any(set(q) != {'source_row_id', 'numbers', 'target'} for q in support)
            or any(p['puzzle'] != by_id[p['puzzle']['source_row_id']] for p in retained['questions'])
            or set(by_id) & {q['source_row_id'] for q in dev}
            or {board(q) for q in support} & {board(q) for q in dev}):
        raise ValueError('Formal support puzzle identities or train/dev isolation changed')
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / 'support120.json'
    payload = {'support': support}
    if manifest.exists() and read_json(manifest) != payload:
        raise ValueError('Refusing to change the frozen Countdown GRPO support manifest')
    if not manifest.exists():
        atomic_json(manifest, payload)
    receipt = {'support_manifest_sha256':digest(manifest),'isolated_dev_sha256':DEV_SHA,
               'isolated_support_receipt_sha256':SUPPORT_SHA,'support_questions':120,'dev_questions':64,
               'verified_preexisting_puzzle_prompts':len(retained['questions']),
               'comparison_digests':{'archive_countdown_handler':ARCHIVE_HANDLER_SHA, 'archive_reward':ARCHIVE_REWARD_SHA,
                                     'official_reward':OFFICIAL_REWARD_SHA},
               'testing_partition_opened':False,'training_dev_overlap_ids_and_numeric_puzzles':0,
               'scope':'Copied only initial support array; isolated existing dev64 receipt supplies comparison identities'}
    atomic_json(output / 'provenance.json', receipt)
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-prefix',type=Path,default=HERE / 'formal_split_seed2861.json')
    p.add_argument('--old-support',type=Path,default=SOURCE / 'support_pairs.json')
    p.add_argument('--old-dev',type=Path,default=SOURCE / 'dev64.json')
    p.add_argument('--out',type=Path,default=OUTPUT)
    args = p.parse_args()
    print(json.dumps(prepare(args.source_prefix,args.old_support,args.old_dev,args.out),indent=2),flush=True)


if __name__ == '__main__':
    main()
