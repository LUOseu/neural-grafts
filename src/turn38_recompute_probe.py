#!/usr/bin/env python3
"""One-factor native KV-capacity probe on previously affected dev questions."""

import argparse
from collections import Counter
from pathlib import Path

from formal_discovery import atomic_json, digest, read_json
from turn37_data import DEV_SHA
from turn37_deveval import make_tickets
from turn38_zero_preempt_eval import ZeroEvaluator, repeats

PROBE_QUESTIONS=10
PROBE_K=8
CONCURRENCY=24
LOW_KV_BLOCKS=1000


def select_probe(rows):
    counts=Counter(r['q'] for r in rows if repeats(r['token_ids']))
    return sorted(sorted(counts,key=lambda q:(-counts[q],q))[:PROBE_QUESTIONS])


def run(args):
    if digest(args.dev)!=DEV_SHA or args.out.exists():
        raise ValueError('Use the exact frozen dev64 and a fresh stress output')
    old=read_json(args.old)
    qids=select_probe(old['rows'])
    if len(qids)!=PROBE_QUESTIONS:
        raise ValueError('Not enough previously affected questions for the fixed procedure')
    questions=read_json(args.dev)['dev']
    arms=('stress','control') if args.stress else ('control',)
    arm=arms[0]
    args.lora=False
    args.max_seqs=CONCURRENCY
    args.fixed_probe_concurrency=True
    args.kv_blocks_override=args.stress_blocks if args.stress else None
    e=ZeroEvaluator(args,questions)
    checkpoint=e.deploy({'exit':str(args.dpo)})
    atomic_json(args.out/'contract.json',{'arm':arm,'old_sha256':digest(args.old),'dev_sha256':DEV_SHA,
               'selected_questions':qids,'selection':'10 questions with largest old repeat counts, then q order',
               'k':PROBE_K,'device':e.metadata,'checkpoint':checkpoint,'locked_loaded':False})
    chosen=[row for row in make_tickets(len(questions),PROBE_K) if row[0] in qids]
    r=e.collect('dpo',arm,PROBE_K,False,chosen)
    atomic_json(args.out/'receipt.json',r)
    if not args.stress and r['preemptions']!=0:
        raise ValueError('Clean probe failed its zero-preemption guard')
    if args.stress and r['preemptions']==0:
        raise ValueError('The deliberate lower-capacity probe failed to create exposure')
    atomic_json(args.out/'summary.json',{'status':'COMPLETE','contract_sha256':digest(args.out/'contract.json'),
                'receipt_sha256':digest(args.out/'receipt.json'),'preemptions':r['preemptions'],
                'wall_s':r['service_wall_s'],'generated_tokens':r['generated_tokens']})
    print(arm,'preemptions',r['preemptions'],'repetitions',sum(x['periodic_repetition'] for x in r['rows']),
          'tokens',r['generated_tokens'],'seconds',r['service_wall_s'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('model','dev','old','out','dpo'):
        p.add_argument(f'--{name}',type=Path,required=True)
    p.add_argument('--gpu',type=int,required=True)
    p.add_argument('--stress',action='store_true')
    p.add_argument('--stress-blocks',type=int,default=LOW_KV_BLOCKS)
    run(p.parse_args())
