#!/usr/bin/env python3
"""Unscored same-seed native Full-LoRA repeatability control for the telemetry sentinel."""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from formal_discovery import atomic_json, digest, read_json
from turn38_countdown import MAX_NEW, MODEL_SHA, guard_gpu, scoring
from turn39_countdown import DEV_SHA
from turn39_countdown_eval import DECODE_SEED, SLOTS


def compare(left, right):
    def first(a,b):
        return next((k for k,(x,y) in enumerate(zip(a,b)) if x != y), min(len(a),len(b)))
    return {'identical_tickets':sum(a==b for a,b in zip(left,right)),
            'common_prefix_tokens':[first(a,b) for a,b in zip(left,right)]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('out','model','archive-judge','official','dev'):
        p.add_argument('--'+k,type=Path,required=True)
    args=p.parse_args()
    os.environ['VLLM_USE_V1']='0'
    import torch
    from importlib.metadata import version
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from native_online_certainty import NativeCertainty
    from native_online_certainty_kernel import read_full_vocabulary

    guard_gpu(torch)
    if digest(args.dev)!=DEV_SHA or digest(args.model/'config.json')!=MODEL_SHA or version('vllm')!='0.8.5.post1':
        raise ValueError('Expected the same native model, runtime and isolated Countdown dev export')
    training=read_json(args.out/'training.json')
    if read_json(args.out/'summary.json')['status']!='COMPLETE' or training['test_used']:
        raise ValueError('The immutable priority Countdown run must be complete before this optional control')
    folder=args.out/'full'
    if any(digest(folder/name)!=sha for name,sha in training['arms']['full']['checkpoint_sha256'].items()):
        raise ValueError('Full PEFT weights changed after the main native comparison')
    record=args.out/'full_lora_repeatability.json'
    if record.exists():
        raise ValueError('Refusing to replace an already measured control')
    setup=perf_counter()
    engine=LLM(model=str(args.model),dtype='bfloat16',tensor_parallel_size=1,max_model_len=2048,
               gpu_memory_utilization=.90,max_num_seqs=SLOTS,max_num_batched_tokens=8192,
               enable_chunked_prefill=True,enable_prefix_caching=True,num_scheduler_steps=1,
               disable_log_stats=True,trust_remote_code=False,enable_lora=True,
               max_loras=1,max_lora_rank=8,lora_extra_vocab_size=256)
    tokenizer=engine.get_tokenizer()
    prompts,_=scoring(args.archive_judge,args.official)
    ids=[{'prompt_token_ids':tokenizer.apply_chat_template(prompts(row),tokenize=True,add_generation_prompt=True)}
         for row in read_json(args.dev)['dev'][:8]]
    active=LoRARequest('turn39_countdown_full',1,str(folder))
    engine.generate([{'prompt_token_ids':[40,50,60]}],SamplingParams(temperature=0,max_tokens=8),
                    lora_request=active,use_tqdm=False)
    capture=NativeCertainty(SimpleNamespace(engine=engine),torch,read_full_vocabulary)
    scheduler=engine.llm_engine.scheduler[0]
    setup_s=perf_counter()-setup
    all_ids={}; receipts={}
    for name in ('plain_a','plain_b','observed'):
        if engine.reset_prefix_cache() is not True:
            raise ValueError('Certificate repeatability requires fresh prefix caches for each repetition')
        params=[SamplingParams(n=1,temperature=.3,top_p=.95,max_tokens=MAX_NEW,seed=DECODE_SEED+q) for q in range(8)]
        preemptions=scheduler.num_cumulative_preemption
        start=perf_counter()
        if name=='observed':
            with capture.record(reference_steps=4):
                predictions=engine.generate(ids,params,lora_request=active,use_tqdm=False)
        else:
            predictions=engine.generate(ids,params,lora_request=active,use_tqdm=False)
        generation_s=perf_counter()-start
        rows=[{'token_ids':list(p.outputs[0].token_ids),'finish_reason':p.outputs[0].finish_reason,'text':p.outputs[0].text}
              for p in predictions]
        proof=capture.reconstruct(rows) if name=='observed' else None
        if len(rows)!=8 or preemptions!=scheduler.num_cumulative_preemption:
            raise ValueError('Same-card unscored LoRA repetition failed no-preemption or request-count check')
        all_ids[name]=[r['token_ids'] for r in rows]
        receipts[name]={'generation_gpu_s':generation_s,'full_allocated_gpu_s':perf_counter()-start,
                         'tokens':sum(len(x) for x in all_ids[name]),'native_preemptions':0,
                         'ticket_token_ids_sha256':[sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()
                                                    for x in all_ids[name]],'capture':proof}
    atomic_json(record,{'scope':'unscored one-card active Full PEFT LoRA repeatability on 8 prior dev prompts only',
         'test_used':False,'dev_sha256':DEV_SHA,'main_summary_sha256':digest(args.out/'summary.json'),
         'main_full_contract_sha256':digest(args.out/'arms/full/contract.json'),'runner_sha256':digest(__file__),
         'seed_schedule':[DECODE_SEED+q for q in range(8)],'setup_gpu_s':setup_s,'rows':receipts,
         'same_seed_repeatability':{'plain_vs_plain':compare(all_ids['plain_a'],all_ids['plain_b']),
         'first_plain_vs_observed':compare(all_ids['plain_a'],all_ids['observed']),
         'second_plain_vs_observed':compare(all_ids['plain_b'],all_ids['observed'])}})


if __name__=='__main__':
    main()
