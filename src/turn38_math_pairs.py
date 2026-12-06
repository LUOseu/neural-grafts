#!/usr/bin/env python3
"""Build a fixed, question-balanced support-only preference bank."""

import argparse
from collections import Counter
from pathlib import Path

from formal_discovery import atomic_json, digest
from turn37_data import PAIR_CAP, load_data

SOURCE_SHA = '37df2e3830da765c319a0953b97eb63a19f3aed85363415fa251fd3b876bcc8b'
MAX_PER_QUESTION = 8


def balanced_pairs(rows):
    eligible=[x for x in rows if x['answer'] and x['finish_reason']=='stop' and len(x['token_ids'])<=PAIR_CAP]
    pair_options=[(g,b) for g in eligible if g['correct'] for b in eligible if not b['correct']]
    counts=Counter()
    output=[]
    while pair_options and len(output)<MAX_PER_QUESTION:
        g,b=min(pair_options,key=lambda v:(counts[v[0]['slot']]+counts[v[1]['slot']],
                                         abs(len(v[0]['token_ids'])-len(v[1]['token_ids'])),
                                         v[0]['slot'],v[1]['slot']))
        output.append([g['slot'],b['slot']])
        counts.update(output[-1])
        pair_options.remove((g,b))
    return output


def build(source):
    if digest(source)!=SOURCE_SHA:
        raise ValueError('Expected the exact Turn37 support-only bank')
    data=load_data(source)
    for q in data['questions']:
        q['pairs']=balanced_pairs(q['tickets'])
    totals={}
    for split in ('fit','calibration','all'):
        groups=[q for q in data['questions'] if split=='all' or q['split']==split]
        pairs=[(q['tickets'][a],q['tickets'][b]) for q in groups for a,b in q['pairs']]
        totals[split]={'questions':len(groups),'paired_questions':sum(bool(q['pairs']) for q in groups),
                       'pairs':len(pairs),'paired_tokens':sum(len(x['token_ids']) for r in pairs for x in r),
                       'positive_longer':sum(len(a['token_ids'])>len(b['token_ids']) for a,b in pairs),
                       'positive_shorter':sum(len(a['token_ids'])<len(b['token_ids']) for a,b in pairs)}
    data['protocol'].update(turn38_source_bank_sha256=SOURCE_SHA,max_pairs_per_question=MAX_PER_QUESTION,
        pair_rule='Full natural-stop normalized-key completions at most 1536 tokens; unique edges chosen by low prior endpoint reuse, then length gap and slot. Equal independent question weight in training.',
        split_unchanged=True,policy_objective='Mean completion log-ratios, beta_eff=10',pair_totals=totals)
    return data


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    data=build(args.source)
    atomic_json(args.out,data)
    load_data(args.out)
    print(data['protocol']['pair_totals'])
