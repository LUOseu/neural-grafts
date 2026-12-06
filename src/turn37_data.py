#!/usr/bin/env python3
"""Pack only the frozen Turn36 support trajectories for Turn37 adaptation."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import random

from formal_discovery import atomic_json, digest, read_json

SUPPORT_SHA = '733ca0c554e9e446dd0eb5c9c0e4163e1d717df941309eaacbe4f4637b4319d5'
RECEIPT_SHA = '6c22467186b17a4ccbad80d1d49eefb598972b3b9ec2b0f7042c2b316a5a7a4a'
DEV_SHA = 'bda5613b0630e6fd7f628c74ce886e8d85c21700d58daf2fcee31daf830d806e'
MODEL_SHA = '7463bb0ea78315365e6c6b74de4e73bbcc8359dfb0c5a737584e077d42c0b03c'
PAIR_CAP = 1536
SPLIT_SEED = 370324
QUESTIONS = 120


def choose_pairs(bank):
    eligible = [r for r in bank if r['answer'] and r['finish_reason']=='stop' and len(r['token_ids'])<=PAIR_CAP]
    good = [r for r in eligible if r['correct']]
    bad = [r for r in eligible if not r['correct']]
    pairs = []
    while good and bad and len(pairs)<2:
        g,b = min(((g,b) for g in good for b in bad),
                  key=lambda gb:(abs(len(gb[0]['token_ids'])-len(gb[1]['token_ids'])),gb[0]['slot'],gb[1]['slot']))
        pairs.append([g['slot'],b['slot']])
        good.remove(g)
        bad.remove(b)
    return pairs


def assign_calibration(categories):
    strata = defaultdict(list)
    for index,category in enumerate(categories):
        strata[category].append(index)
    quotas = {name:len(rows)*24/len(categories) for name,rows in strata.items()}
    counts = {name:int(q) for name,q in quotas.items()}
    remainder = 24-sum(counts.values())
    for name in sorted(quotas,key=lambda s:(-(quotas[s]-counts[s]),s))[:remainder]:
        counts[name] += 1
    rng = random.Random(SPLIT_SEED)
    return {q for name in sorted(strata) for q in rng.sample(strata[name],counts[name])}


def load_data(path):
    b = read_json(path)
    q = b['questions']
    if (len(q)!=QUESTIONS or b['protocol']['source_receipt_sha256']!=RECEIPT_SHA
            or b['protocol']['support_sha256']!=SUPPORT_SHA or b['protocol']['locked_test_opened']
            or [r['q'] for r in q]!=list(range(QUESTIONS)) or len({r['source_row_id'] for r in q})!=QUESTIONS
            or Counter(r['split'] for r in q)!={'fit':96,'calibration':24}):
        raise ValueError('Training bank is not the exact isolated Turn37 support panel')
    return b


def build(receipt,support):
    if digest(receipt)!=RECEIPT_SHA or digest(support)!=SUPPORT_SHA:
        raise ValueError('Unexpected frozen Turn36 source or support digest')
    p=read_json(support)
    dev_free=p['support']
    d=read_json(receipt)
    Questions=[]
    categories=[]
    for q,(ref,bank) in enumerate(zip(dev_free,d['first'][:QUESTIONS])):
        if (d['outcomes'][q]['source_row_id']!=ref['source_row_id'] or d['outcomes'][q]['panel']!='support'
                or ref['level']!=5 or [r['slot'] for r in bank]!=list(range(12)) or any(r['q']!=q for r in bank)):
            raise ValueError('Archive does not match the ordered support panel')
        prompt=bank[0]['prompt_token_ids']
        if any(r['prompt_token_ids']!=prompt or r['tokens']!=len(r['token_ids']) or not r['token_ids'] for r in bank):
            raise ValueError('A support record lost prompt or completion token identity')
        rows=[{k:r[k] for k in ('slot','token_ids','correct','strict_correct','finish_reason','answer')} for r in bank]
        n=sum(r['correct'] for r in rows)
        categories.append('mixed' if 0<n<12 else 'positive' if n else 'negative')
        Questions.append({'q':q,'source_row_id':ref['source_row_id'],'prompt_token_ids':prompt,
                          'tickets':rows,'pairs':choose_pairs(rows)})
    if len(Questions)!=QUESTIONS or sum(r['correct'] for q in Questions for r in q['tickets'])!=726:
        raise ValueError('Archived support counts did not reproduce')
    cal=assign_calibration(categories)
    for row in Questions:
        row['split']='calibration' if row['q'] in cal else 'fit'
    by_panel = {}
    for name in ('fit','calibration','all'):
        qs=[q for q in Questions if name=='all' or q['split']==name]
        p=[(q['tickets'][i],q['tickets'][j]) for q in qs for i,j in q['pairs']]
        by_panel[name]={'questions':len(qs),'positive_tickets':sum(r['correct'] for q in qs for r in q['tickets']),
                        'negative_tickets':sum(not r['correct'] for q in qs for r in q['tickets']),
                        'paired_questions':sum(bool(q['pairs']) for q in qs),'pairs':len(p),
                        'paired_tokens':sum(len(a['token_ids'])+len(b['token_ids']) for a,b in p),
                        'positive_longer_pairs':sum(len(a['token_ids'])>len(b['token_ids']) for a,b in p),
                        'positive_shorter_pairs':sum(len(a['token_ids'])<len(b['token_ids']) for a,b in p)}
    return {'questions':Questions,'protocol':{'source_receipt_sha256':RECEIPT_SHA,'support_sha256':SUPPORT_SHA,
                                             'locked_test_opened':False,'training_dev_records':0,
                                             'split_seed':SPLIT_SEED,'pair_cap_tokens':PAIR_CAP,
                                             'pair_rule':'At most two disjoint pairs per q; valid normalized boxed answer, natural stop and full completion ≤1536. Greedy smallest absolute length gap, then slots.',
                                             'rft_rule':'Positive normalized-judge archived trajectories, no appended synthetic EOS.',
                                             'source_counts':by_panel}}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('receipt','support','out'):
        p.add_argument(f'--{name}',type=Path,required=True)
    args=p.parse_args()
    result=build(args.receipt,args.support)
    atomic_json(args.out,result)
    load_data(args.out)
    print(result['protocol']['source_counts'])
