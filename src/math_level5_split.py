#!/usr/bin/env python3
"""Freeze Level 5 MATH splits using only existing support membership and source provenance."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import random
import re

from formal_discovery import atomic_json, digest, read_json
from math_pilot_data import PROMPT, boxed_answer, has_embedded_choices, problem_key

SEED = 260420
COUNTS = {'support_extra': 80, 'dev': 64, 'test': 256}


def subject_counts(n, names, offset=0):
    each, remainder = divmod(n, len(names))
    extra = {(offset+i) % len(names) for i in range(remainder)}
    return {name: each + (i in extra) for i,name in enumerate(names)}


def pick(rows, old_support, pilot, subjects, seed=SEED):
    rng = random.Random(seed)
    subjects = sorted(subjects)
    rng.shuffle(subjects)
    prior = [r for r in old_support if r['level'] == 5]
    if len(prior) != 40 or len(old_support) != 120 or len(pilot) != 64:
        raise ValueError('Expected the original 40 L5 support questions and 64 pilot questions')
    banned = {problem_key(r['problem']) for r in [*old_support, *pilot]}
    counts = {part: Counter(problem_key(r['problem']) for r in source) for part,source in rows.items()}
    overlap = counts['train'].keys() & counts['test'].keys()
    pools, exclusions, eligible = {}, {}, {}
    support_ids = {r['source_row_id']: r for r in prior}
    for partition, source in rows.items():
        skipped = Counter()
        pools[partition] = defaultdict(list)
        for item in source:
            problem = item['problem']
            key = problem_key(problem)
            if item['level'] != 5:
                continue
            if key in overlap or counts[partition][key] != 1:
                skipped['duplicate'] += 1
                continue
            if has_embedded_choices(problem):
                skipped['embedded_choice'] += 1
                continue
            answer = boxed_answer(item['solution'])
            if not answer:
                skipped['missing_reference'] += 1
                continue
            if item['source_row_id'] in support_ids:
                old = support_ids.pop(item['source_row_id'])
                if partition != 'train' or key != problem_key(old['problem']) or answer != old['ground_truth']:
                    raise ValueError('Retained support row does not match the official train source')
            if key in banned:
                skipped['seen_support_or_pilot'] += 1
                continue
            pools[partition][item['subject']].append({
                **{key: item[key] for key in ('problem','level','subject','source_row_id')}, 'ground_truth': answer,
                'messages': [{'role':'user','content': problem+'\n\n'+PROMPT}]})
        for pool in pools[partition].values():
            pool.sort(key=lambda r: r['source_row_id'])
            rng.shuffle(pool)
        eligible[partition] = {subject: len(pools[partition][subject]) for subject in sorted(subjects)}
        exclusions[partition] = dict(skipped)
    if support_ids:
        raise ValueError('Could not verify every reused L5 support row')
    selected, offset = {}, 0
    for name,n in COUNTS.items():
        partition = 'test' if name == 'test' else 'train'
        output = []
        quotas = subject_counts(n,subjects,offset)
        if name == 'support_extra':
            original_counts = Counter(r['subject'] for r in prior)
            quotas = {subject: quota-original_counts[subject]
                      for subject,quota in subject_counts(n+len(prior),subjects,offset).items()}
        for subject,target in quotas.items():
            pool = pools[partition][subject]
            if not 0 <= target <= len(pool):
                raise ValueError(f'{name}/{subject} has {len(pool)} eligible with target {target}')
            output.extend(pool.pop() for _ in range(target))
        rng.shuffle(output)
        selected[name] = output
        offset = (offset+n) % len(subjects)
    panels = {'support':prior+selected['support_extra'], 'dev':selected['dev'], 'test':selected['test']}
    keys = [problem_key(r['problem']) for panel in panels.values() for r in panel]
    if len(keys)!=len(set(keys)) or any(problem_key(r['problem']) in banned for n in ('dev','test') for r in panels[n]):
        raise ValueError('Level 5 panels are not disjoint from known prompts')
    return panels, {'eligible_after_all_exclusions': eligible, 'eligible_counts': {p:sum(s.values()) for p,s in eligible.items()},
                    'level5_raw_counts': {p:sum(r['level']==5 for r in rs) for p,rs in rows.items()}, 'exclusions':exclusions,
                    'subject_counts':{p:dict(sorted(Counter(r['subject'] for r in rr).items())) for p,rr in panels.items()},
                    'reused_support_count':len(prior), 'added_support_count':len(selected['support_extra'])}


def freeze(path, data):
    if path.exists() and read_json(path)!=data:
        raise ValueError(f'Refusing to change frozen Level 5 artifact {path}')
    atomic_json(path,data)


def run(args):
    from pyarrow import parquet

    old = read_json(args.old_support)['support']
    pilot = read_json(args.pilot)
    source_hashes = pilot['provenance']['source_sha256']
    subjects = sorted({name.split('/')[0] for name in source_hashes})
    if len(subjects)!=7 or len(source_hashes)!=14:
        raise ValueError('Expected 14 original audited MATH partition files')
    source = {}
    for partition, expected in [('train',7500),('test',5000)]:
        result = []
        for subject in subjects:
            name = f'{subject}/{partition}-00000-of-00001.parquet'
            path = args.dataset/name
            if digest(path)!=source_hashes[name]:
                raise ValueError(f'Original source hash mismatch {name}')
            for i,r in enumerate(parquet.read_table(path,columns=['problem','level','solution']).to_pylist()):
                match = re.fullmatch(r'Level ([1-5])',r['level'])
                result.append(r | {'level': int(match[1]) if match else None,
                                   'subject':subject,'source_row_id':f'{subject}/{partition}:{i}'})
        if len(result)!=expected:
            raise ValueError(f'Unexpected official partition size for {partition}')
        source[partition] = result
    panels, audit = pick(source,old,pilot['dev'],subjects)
    metadata = {'scope':'MATH Level 5, non-choice','seed':SEED,'source_sha256':source_hashes,
                'old_support_sha256':digest(args.old_support),'prior_pilot_sha256':digest(args.pilot),
                'design':'First 40 support from completed original support, followed by 80 additional official train rows; no observed prompts in dev or test.',
                'sampler_sha256': digest(Path(__file__)),
                'judge_sha256':digest(Path(__file__).with_name('math_pilot_data.py'))}|audit
    args.out.mkdir(parents=True,exist_ok=True)
    formal = args.out/'math_l5_formal_split.json'
    freeze(formal,panels|{'provenance':metadata})
    checksum = digest(formal)
    for filename,kind,panel in [('math_l5_support120.json','support',panels['support']),
                                ('math_l5_support_extra80.json','support',panels['support'][40:]),
                                ('math_l5_dev64.json','dev',panels['dev'])]:
        freeze(args.out/filename,{kind:panel,'provenance':{'parent_formal_split_sha256':checksum,
                                                                'export':filename.removesuffix('.json')}})
    print('MATH_LEVEL5_FROZEN',checksum,audit,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('dataset','old-support','pilot','out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    run(parser.parse_args())


if __name__=='__main__':
    main()
