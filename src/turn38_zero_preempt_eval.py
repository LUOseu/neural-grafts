#!/usr/bin/env python3
"""Dev-only vLLM evaluation with an enforced zero-recompute scheduler budget."""

import argparse
import math
import os
from pathlib import Path
from time import perf_counter

from formal_discovery import atomic_json, digest, read_json
from level5_synthesis_race import prompt_record
from math_pilot_data import boxed_answer, grade, symbolic_module
from turn37_data import DEV_SHA, MODEL_SHA
from turn37_deveval import DECODE_SEED, LIMIT, TEMPERATURE, TOP_P, make_tickets
from turn37_native_deveval import UUIDS as TURN37_UUIDS

UUIDS = TURN37_UUIDS | {2:"GPU-12f867e4-0321-d796-ac8d-d5e97883d1f0", 3:"GPU-c2315efa-1eda-22b3-3fea-3afe285fa62a"}

MAX_SEQS=64
MEMORY=.90


def safe_window(blocks,block_size,max_prompt,max_new,requested):
    need=math.ceil((max_prompt+max_new+2)/block_size)
    slots=int(.97*blocks)//need
    if slots<1:
        raise ValueError('The physical KV allocation cannot fit even one full generation')
    return min(requested,slots)


def repeats(ids):
    """Flag any contiguous periodic run of >=96 tokens and >=8 periods."""
    for period in range(1,min(48,len(ids)//8)+1):
        streak=period
        for i in range(period,len(ids)):
            if ids[i]==ids[i-period]:
                streak+=1
                if streak>=max(96,8*period):
                    return True
            else:
                streak=period
    return False


def diagnostic_cells():
    return [('dpo',12),('base',12),('base',4),('dpo',4),('base',8),('dpo',8)]


def matrix_cells(specs,profile):
    modes=[('greedy_k1',1,True),('sample_k1',1,False),('sample_k4',4,False),
           ('sample_k8',8,False),('sample_k12',12,False)]
    if profile=='low':
        modes=modes[:3]
    elif profile=='high':
        modes=modes[3:]
    elif profile in ('k8','k12'):
        modes=[info for info in modes if info[0]==f'sample_{profile}']
    return [(arm,mode,k,greedy) for mode,k,greedy in modes for arm in specs]


class ZeroEvaluator:
    def __init__(self,args,questions):
        os.environ['VLLM_USE_V1']='0'
        import torch
        from vllm import LLM,SamplingParams
        from importlib.metadata import version
        if (torch.cuda.device_count()!=1 or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(args.gpu)
                or f'GPU-{torch.cuda.get_device_properties(0).uuid}'!=UUIDS[args.gpu]):
            raise ValueError('Expected a physically pinned BKS RTX 3090')
        if version('vllm')!='0.8.5.post1' or digest(args.model/'config.json')!=MODEL_SHA:
            raise ValueError('Expected pinned native V0 Qwen checkpoint')
        symbolic_module()
        self.torch,self.params,self.questions=torch,SamplingParams,questions
        self.model_path=args.model
        start=perf_counter()
        lora={'enable_lora':True,'max_loras':1,'max_lora_rank':8,'lora_extra_vocab_size':256} if args.lora else {'enable_lora':False}
        requested=getattr(args,'max_seqs',MAX_SEQS)
        override=getattr(args,'kv_blocks_override',None)
        allocation={} if override is None else {'num_gpu_blocks_override':override}
        self.native=LLM(model=str(args.model),dtype='bfloat16',tensor_parallel_size=1,max_model_len=4096,
                        gpu_memory_utilization=MEMORY,max_num_seqs=requested,max_num_batched_tokens=8192,
                        enable_prefix_caching=True,enable_chunked_prefill=True,num_scheduler_steps=1,
                        disable_log_stats=True,trust_remote_code=False,**lora,**allocation)
        self.tokenizer=self.native.get_tokenizer()
        self.prompts=[]
        for row in questions:
            templ=self.tokenizer.apply_chat_template(row['messages'],tokenize=False,add_generation_prompt=True)
            self.prompts.append(list(self.tokenizer.encode(templ,add_special_tokens=False)))
        e=self.native.llm_engine
        self.scheduler,=e.scheduler
        cfg=e.cache_config
        if not isinstance(cfg.num_gpu_blocks,int) or cfg.num_gpu_blocks<1:
            raise ValueError('The initialized native KV block capacity is missing')
        safe=safe_window(cfg.num_gpu_blocks,cfg.block_size,max(map(len,self.prompts)),LIMIT,requested)
        cap=requested if getattr(args,'fixed_probe_concurrency',False) else safe
        if override is None and cap>safe:
            raise ValueError('Control condition is not safely provisioned')
        self.scheduler.scheduler_config.max_num_seqs=cap
        self.steps=[]
        native_schedule=self.scheduler.schedule
        def observe():
            result=native_schedule()
            if result[1].scheduled_seq_groups:
                self.steps.append(len(result[1].scheduled_seq_groups))
            return result
        self.scheduler.schedule=observe
        self.metadata={'device':torch.cuda.get_device_name(0),'gpu_uuid':UUIDS[args.gpu],'torch':torch.__version__,
                       'vllm':version('vllm'),'transformers':version('transformers'),'vllm_engine':'V0',
                       'enable_lora':args.lora,'gpu_memory_utilization':MEMORY,'requested_max_num_seqs':requested, 'kv_blocks_override':override,
                       'effective_max_num_seqs':cap,'allocated_gpu_kv_blocks':cfg.num_gpu_blocks,
                       'kv_block_size':cfg.block_size,'max_native_prompt_tokens':max(map(len,self.prompts)),
                       'temperature':TEMPERATURE,'top_p':TOP_P,'max_tokens':LIMIT}
        self.internal=e.model_executor.driver_worker.model_runner.model
        self.head=self.internal.logits_processor
        project=self.head._get_logits
        self.dim=self.internal.config.hidden_size
        self.vocab=self.internal.config.vocab_size
        self.active=None
        self.request=None
        def transform(hidden,lm_head,bias=None):
            raw=project(hidden,lm_head,bias)
            if self.active is None:
                return raw
            kind,a,b=self.active
            if raw is None or raw.shape[-1]<self.vocab:
                raise ValueError('Native logit vocabulary mismatch')
            result=raw[...,:self.vocab].float()
            result=result+a if kind=='bias' else result+((hidden.float()@a)@b)
            if raw.shape[-1]>self.vocab:
                result=torch.cat((result,raw[...,self.vocab:].float()),dim=-1)
            return result
        self.head._get_logits=transform
        self.setup_s=perf_counter()-start
        # Synthetic smoke, no dev grade or policy selection.
        self.native.generate([prompt_record([40,50,60])],self.params(temperature=0,max_tokens=8),use_tqdm=False)
        if self.scheduler.num_cumulative_preemption!=0:
            raise ValueError('Warmup already violated the zero-preemption invariant')
        self.warm_s=perf_counter()-start-self.setup_s

    def deploy(self,spec):
        self.active,self.request=None,None
        details={}
        if spec.get('fit_summary'):
            details['fit_summary_sha256']=digest(Path(spec['fit_summary']))
        if spec.get('lora'):
            from vllm.lora.request import LoRARequest
            p=Path(spec['lora'])
            if not self.metadata['enable_lora'] or not (p/'adapter_model.safetensors').is_file():
                raise ValueError('Matched official LoRA artifact required')
            cfg=read_json(p/'adapter_config.json')
            if cfg.get('r')!=8 or set(cfg.get('target_modules',()))!={'q_proj','v_proj'}:
                raise ValueError('Invalid LoRA topology for this runtime')
            self.request=LoRARequest('turn38_depth',int(spec['lora_id']),str(p))
            details['lora_sha256']=digest(p/'adapter_model.safetensors')
        if spec.get('exit'):
            p=Path(spec['exit'])
            state=self.torch.load(p,weights_only=True,map_location='cpu')
            if state['kind']=='bias':
                a=state['bias'].cuda().float()
                if a.shape!=(self.vocab,) or not a.isfinite().all():
                    raise ValueError('Invalid exit bias')
                self.active=('bias',a,None)
            else:
                a,b=state['A'].cuda().float(),state['B'].cuda().float()
                if a.ndim!=2 or a.shape[0]!=self.dim or a.shape[1] not in (32,64):
                    raise ValueError('Invalid rank for exit projection')
                if b.shape!=(a.shape[1],self.vocab) or not a.isfinite().all() or not b.isfinite().all():
                    raise ValueError('Invalid exit factors')
                self.active=('rank',a,b)
            details['exit_sha256']=digest(p)
        return details

    def collect(self,arm,mode,k,greedy,wanted=None,max_new=LIMIT):
        if self.native.reset_prefix_cache() is not True:
            raise ValueError('Cannot isolate native mode')
        wanted=make_tickets(len(self.questions),k) if wanted is None else wanted
        prompts=[prompt_record(self.prompts[q]) for q,_,_ in wanted]
        params=[self.params(n=1,temperature=0.0 if greedy else TEMPERATURE,
                            top_p=1. if greedy else TOP_P,max_tokens=max_new,seed=seed)
                for _,_,seed in wanted]
        self.steps.clear()
        before=self.scheduler.num_cumulative_preemption
        start=perf_counter()
        received=self.native.generate(prompts,params,lora_request=self.request,use_tqdm=False)
        gen=perf_counter()-start
        observed=self.scheduler.num_cumulative_preemption-before
        if len(received)!=len(wanted):
            raise ValueError('Native mode returned an incomplete ballot set')
        rows=[]
        for result,(q,slot,seed) in zip(received,wanted):
            if list(result.prompt_token_ids)!=self.prompts[q] or len(result.outputs)!=1:
                raise ValueError('Native evaluation changed prompt or request count')
            one,=result.outputs
            ids=list(one.token_ids)
            rows.append({'q':q,'slot':slot,'seed':seed,'source_row_id':self.questions[q]['source_row_id'],
                         'token_ids':ids,'tokens':len(ids),'text':one.text,'finish_reason':one.finish_reason,
                         'has_boxed':bool(boxed_answer(one.text))})
        wall=perf_counter()-start
        then=perf_counter()
        for row in rows:
            d=grade(row['text'],self.questions[row['q']])
            row.update(answer=d['normalized_key'],correct=d['normalized_correct'],
                       strict_answer=d['strict_answer'],strict_correct=d['strict_correct'],
                       strict_format=bool(d['strict_answer']),periodic_repetition=repeats(row['token_ids']))
        return {'arm':arm,'mode':mode,'question_count':len({q for q,_,_ in wanted}),'rows':rows,'service_wall_s':wall,
                'generation_wall_s':gen,'grading_wall_s':perf_counter()-then,
                'generated_tokens':sum(r['tokens'] for r in rows),'preemptions':observed,
                'max_observed_scheduled_sequences':max(self.steps,default=0),
                'mean_scheduled_sequences':sum(self.steps)/len(self.steps) if self.steps else None}


def run(args):
    if digest(args.dev)!=DEV_SHA or args.out.exists():
        raise ValueError('Use the exact isolated dev64 and a fresh result path')
    packed=read_json(args.dev)
    questions=packed['dev']
    if set(packed)!={'dev','provenance'} or len(questions)!=64 or len({q['source_row_id'] for q in questions})!=64:
        raise ValueError('Only the frozen standalone dev64 is accepted')
    if args.kind=='diagnostic':
        specs={'base':{},'dpo':{'exit':str(args.dpo)}}
        cells=[(arm,f'sample_k{k}',k,False) for arm,k in diagnostic_cells()]
        if args.lora or args.dpo is None:
            raise ValueError('Diagnostic requires original DPO and LoRA disabled')
    else:
        specs=read_json(args.arms)
        if not args.anchor and (list(specs)[0]!='base' or len(specs)<2):
            raise ValueError('Every matrix profile needs a matched Base anchor')
        if args.anchor and 'base' in specs:
            raise ValueError('The follow-up uses, but must not duplicate, the measured Base anchor')
        cells=matrix_cells(specs,args.profile)
    engine=ZeroEvaluator(args,questions)
    if args.anchor:
        recorded=read_json(args.anchor)
        if recorded['status']!='COMPLETE' or recorded['device']!=engine.metadata:
            raise ValueError('The follow-up must match the measured Base physical GPU and runtime exactly')
        if any(f'base/{mode}' not in recorded['receipts_sha256'] for _,mode,_,_ in cells):
            raise ValueError('Missing same-mode Base anchor')
    atomic_json(args.out/'contract.json',{'dev_sha256':DEV_SHA,'runner_sha256':digest(__file__),
                'cells':cells,'locked_loaded':False,'temperature':TEMPERATURE,'top_p':TOP_P,'seed':DECODE_SEED,
                'periodic_repetition_rule':'contiguous token period <=48, run >=max(96,8*period)',
                'device':engine.metadata,'setup_s':engine.setup_s,'warmup_s':engine.warm_s,
                'profile':args.profile if args.kind=='matrix' else 'diagnostic',
                'arm_specs_sha256':digest(args.arms) if args.arms else None,
                'anchor_summary_sha256':digest(args.anchor) if args.anchor else None})
    receipts={}
    for arm,mode,k,greedy in cells:
        atomic_json(args.out/'progress.json',{'status':'RUNNING','arm':arm,'mode':mode,'finished':list(receipts)})
        checkpoint=engine.deploy(specs[arm])
        value=engine.collect(arm,mode,k,greedy)
        path=args.out/'arms'/arm/f'{mode}.json'
        atomic_json(path,value|{'checkpoint':checkpoint})
        if value['preemptions']!=0:
            atomic_json(args.out/'progress.json',{'status':'INVALID_PREEMPTION','arm':arm,'mode':mode,
                                                   'preemptions':value['preemptions'],'finished':list(receipts)})
            raise ValueError(f'{arm}/{mode} had {value["preemptions"]} preemptions; not a valid clean arm')
        receipts[f'{arm}/{mode}']=digest(path)
        print(arm,mode,value['generated_tokens'],round(value['service_wall_s'],3),'preemptions 0',flush=True)
    atomic_json(args.out/'summary.json',{'status':'COMPLETE','device':engine.metadata,'receipts_sha256':receipts,
                                        'contract_sha256':digest(args.out/'contract.json')})
    atomic_json(args.out/'progress.json',{'status':'COMPLETE','finished':list(receipts)})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for a in ('model','dev','out'):
        p.add_argument(f'--{a}',required=True,type=Path)
    p.add_argument('--kind',choices=('diagnostic','matrix'),required=True)
    p.add_argument('--gpu',type=int,choices=UUIDS,default=1)
    p.add_argument('--dpo',type=Path)
    p.add_argument('--arms',type=Path)
    p.add_argument('--lora',action='store_true')
    p.add_argument('--anchor',type=Path)
    p.add_argument('--profile',choices=('all','low','high','k8','k12'),default='all')
    run(p.parse_args())
