#!/usr/bin/env python3
"""Same-card frozen dev64 evaluation for the Turn37 exit-adaptation pilot."""

import argparse
from importlib.metadata import version
import math
import os
from pathlib import Path
import random
from time import perf_counter

from formal_discovery import atomic_json, digest, read_json
from math_pilot_data import boxed_answer, grade, symbolic_module
from turn37_data import DEV_SHA, MODEL_SHA

GPU_UUID = 'GPU-dc3a1e64-31d9-7119-f292-487343d1fa33'
ARMS = ('base','rank0_rft','exit_rft','dpo','entropy_dpo','peft')
DECODE_SEED = 370633
LIMIT = 2048
TEMPERATURE = .6
TOP_P = .95
BATCH = 40


def make_tickets(n,k):
    return [(q,slot,DECODE_SEED+4096*slot+q) for q in range(n) for slot in range(k)]


def first_slot_rows(rows):
    return [row for row in rows if row['slot']==0]


def eos_ids(token):
    return set(token) if isinstance(token,(list,tuple)) else {token}


def sampled_ids(logits, uniform, torch):
    """Exact float32 nucleus sampling, with a full sort only for wide nuclei."""
    scaled = logits.float()/TEMPERATURE
    normalizer = scaled.logsumexp(dim=-1,keepdim=True)
    width = min(128,scaled.shape[-1])
    values, ids = scaled.topk(width,dim=-1,largest=True,sorted=True)
    cumulative = (values-normalizer).exp().cumsum(dim=-1)
    def locate(cdf,rank,u):
        allowed=(cdf<TOP_P).sum(dim=-1).clamp(max=cdf.shape[-1]-1)
        total=cdf.gather(1,allowed[:,None])[:,0]
        index=(cdf < (u*total)[:,None]).sum(dim=-1).minimum(allowed)
        return rank.gather(1,index[:,None])[:,0]
    out=locate(cumulative,ids,uniform)
    if width<scaled.shape[-1]:
        fallback=(cumulative[:,-1] < TOP_P).nonzero(as_tuple=True)[0]
        if fallback.numel()>0:
            full,order=scaled.index_select(0,fallback).sort(dim=-1,descending=True,stable=True)
            cdf=(full-normalizer.index_select(0,fallback)).exp().cumsum(dim=-1)
            out.index_copy_(0,fallback,locate(cdf,order,uniform.index_select(0,fallback)))
    return out


class Runtime:
    def __init__(self,model_path,questions,arm,checkpoint):
        import torch
        from transformers import AutoModelForCausalLM,AutoTokenizer
        if (torch.cuda.device_count()!=1 or os.environ.get('CUDA_VISIBLE_DEVICES')!='1'
                or f'GPU-{torch.cuda.get_device_properties(0).uuid}'!=GPU_UUID):
            raise ValueError('Expected the physically leased BKS GPU1 for all dev comparisons')
        if digest(model_path/'config.json')!=MODEL_SHA:
            raise ValueError('The baseline Qwen checkpoint changed')
        symbolic_module()
        self.torch = torch
        self.metadata={'device':torch.cuda.get_device_name(0),'gpu_uuid':GPU_UUID,'torch':torch.__version__,
                       'transformers':version('transformers'),'batch':BATCH,
                       'temperature':TEMPERATURE,'top_p':TOP_P,'max_tokens':LIMIT}
        begin=perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(model_path,local_files_only=True,trust_remote_code=False)
        self.model=AutoModelForCausalLM.from_pretrained(model_path,torch_dtype=torch.bfloat16,
                device_map={'':'cuda:0'},local_files_only=True,trust_remote_code=False,attn_implementation='sdpa').eval()
        self.model.requires_grad_(False)
        self.stop=eos_ids(self.model.generation_config.eos_token_id)
        self.pad=self.tokenizer.pad_token_id
        self.questions=questions
        self.prompts=[list(self.tokenizer.apply_chat_template(q['messages'],tokenize=True,add_generation_prompt=True))
                      for q in questions]
        if arm=='peft':
            from peft import PeftModel
            self.model=PeftModel.from_pretrained(self.model,checkpoint,is_trainable=False).eval()
            self.metadata['peft']=version('peft')
        elif arm!='base':
            ckpt=torch.load(checkpoint,weights_only=True,map_location='cpu')
            kind=ckpt['kind']
            if (arm=='rank0_rft' and kind!='bias') or (arm!='rank0_rft' and kind!='rank'):
                raise ValueError('Checkpoint type differs from declared arm')
            width=self.model.config.vocab_size
            if kind=='bias':
                bias=ckpt['bias'].cuda().float()
                if bias.shape!=(width,) or not bias.isfinite().all():
                    raise ValueError('Expected one finite vocabulary offset')
                def corrected(module,args,logits):
                    return logits.float()+bias
            else:
                A,B=ckpt['A'].cuda().float(),ckpt['B'].cuda().float()
                if (A.shape!=(self.model.config.hidden_size,32) or B.shape!=(32,width)
                        or not A.isfinite().all() or not B.isfinite().all()):
                    raise ValueError('Expected finite rank-32 final-logit factors')
                def corrected(module,args,logits):
                    return logits.float()+((args[0].float()@A)@B)
            self.model.lm_head.register_forward_hook(corrected)
        torch.cuda.synchronize()
        self.setup_s=perf_counter()-begin

    def batch(self,offers,greedy,limit):
        t=self.torch
        prompts=[self.prompts[q] for q,_,_ in offers]
        n=len(prompts); width=max(map(len,prompts))
        current=t.tensor([[self.pad]*(width-len(p))+p for p in prompts],device='cuda',dtype=t.long)
        mask=t.tensor([[0]*(width-len(p))+[1]*len(p) for p in prompts],device='cuda',dtype=t.long)
        tables=[]
        if not greedy:
            for _,_,seed in offers:
                gen=random.Random(seed)
                tables.append([gen.random() for _ in range(limit)])
            uniform=t.tensor(tables,device='cuda',dtype=t.float32)
        tracks=[[] for _ in offers]
        alive=[True]*n
        order=list(range(n))
        cache=None
        with t.inference_mode():
            for step in range(limit):
                pos=(mask.cumsum(dim=-1)-1).clamp_min(0)[:,-current.shape[1]:]
                output=self.model(input_ids=current,attention_mask=mask,position_ids=pos,
                                  past_key_values=cache,use_cache=True,logits_to_keep=1,return_dict=True)
                cache=output.past_key_values
                logits=output.logits[:,-1,:]
                if greedy:
                    draw=logits.argmax(dim=-1)
                else:
                    draw=sampled_ids(logits,uniform[:,step],t)
                values=draw.tolist()
                for i,token in enumerate(values):
                    if alive[i]:
                        tracks[order[i]].append(token)
                        if token in self.stop:
                            alive[i]=False
                kept=sum(alive)
                if not kept:
                    break
                mask=t.cat((mask,t.tensor(alive,dtype=t.long,device='cuda')[:,None]),dim=-1)
                current=draw[:,None]
                if kept <= .75*len(alive) and step+1<limit:
                    active=[i for i,keep in enumerate(alive) if keep]
                    keep=t.tensor(active,dtype=t.long,device='cuda')
                    cache.batch_select_indices(keep)
                    mask=mask.index_select(0,keep)
                    current=current.index_select(0,keep)
                    order=[order[i] for i in active]
                    if not greedy:
                        uniform=uniform.index_select(0,keep)
                    alive=[True]*kept
        return tracks

    def collect(self, offers, greedy, progress, arm, mode, limit=LIMIT, score=True):
        start=perf_counter()
        rows=[]
        inf=0.
        for a in range(0,len(offers),BATCH):
            batch=offers[a:a+BATCH]
            phase=perf_counter()
            tracks=self.batch(batch,greedy,limit)
            self.torch.cuda.synchronize()
            inf+=perf_counter()-phase
            for (q,slot,seed),ids in zip(batch,tracks):
                text=self.tokenizer.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
                rows.append({'q':q,'slot':slot,'seed':seed,'source_row_id':self.questions[q]['source_row_id'],
                             'token_ids':ids,'tokens':len(ids),'text':text,
                             'finish_reason':'stop' if ids and ids[-1] in self.stop else 'length',
                             'has_boxed':bool(boxed_answer(text))})
            if progress:
                atomic_json(progress,{'status':'RUNNING','arm':arm,'mode':mode,'tickets':len(rows),
                                      'target_tickets':len(offers),'generation_seconds':inf})
        wall=perf_counter()-start
        graded=perf_counter()
        if score:
            for row in rows:
                add=grade(row['text'],self.questions[row['q']])
                row.update(answer=add['normalized_key'],correct=add['normalized_correct'],
                           strict_answer=add['strict_answer'],strict_correct=add['strict_correct'],
                           strict_format=bool(add['strict_answer']))
        return {'arm':arm,'mode':mode,'question_count':len(self.questions),'rows':rows,
                'generation_wall_s':inf,'service_wall_s':wall,'grading_wall_s':perf_counter()-graded,
                'generated_tokens':sum(r['tokens'] for r in rows),'replay':False}


def run(args):
    if digest(args.dev)!=DEV_SHA:
        raise ValueError('The frozen dev64 digest differs')
    v=read_json(args.dev)
    questions=v['dev']
    if set(v)!={'dev','provenance'} or len(questions)!=64 or len({q['source_row_id'] for q in questions})!=64:
        raise ValueError('Expected the isolated dev64 export')
    if args.arm!='base' and args.checkpoint is None:
        raise ValueError('A frozen checkpoint is required')
    out=args.out/'arms'/args.arm
    if out.exists():
        raise ValueError('Use a new run location for repeated evaluation, or continue another arm')
    out.mkdir(parents=True)
    modes=[('greedy_k1',True,1),('sample_k4',False,4)]
    if args.arm=='base':
        modes.extend([('sample_k12',False,12),('sample_k8',False,8)])
    atomic_json(out/'contract.json',{'dev_sha256':DEV_SHA,'arm':args.arm,'seed':DECODE_SEED,
                       'k_modes':[row[0] for row in modes],
                       'sample_k1':'exact slot 0 replay of sampled K4, no independent GPU-h',
                       'decoding':'HF BF16 SDPA, independent per-ticket CPU seeded uniform tables; full policy nucleus T=.6 p=.95',
                       'grade_excluded_from_service_wall':True,'locked_loaded':False,
                       'checkpoint_path':str(args.checkpoint) if args.checkpoint else None,
                       'checkpoint_sha256':digest(args.checkpoint) if args.checkpoint and args.checkpoint.is_file() else None,
                       'adapter_sha256':{f.name:digest(f) for f in sorted(args.checkpoint.glob('*')) if f.is_file()
                                         and f.suffix in ('.json','.safetensors')}
                                         if args.checkpoint and args.checkpoint.is_dir() else None,
                       'runner_sha256':digest(__file__)})
    progress = out/'progress.json'
    atomic_json(progress,{'status':'SETUP','arm':args.arm})
    engine=Runtime(args.model,questions,args.arm,args.checkpoint)
    # Constant tiny warm-up samples only the mechanically frozen first two prompts.
    engine.collect(make_tickets(2,1),False,None,args.arm,'smoke',limit=8,score=False)
    modes_hash={}
    for mode,greedy,k in modes:
        result=engine.collect(make_tickets(len(questions),k),greedy,progress,args.arm,mode)
        path=out/f'{mode}.json'; atomic_json(path,result)
        modes_hash[mode]=digest(path)
        print(f'{args.arm} {mode} {result["generated_tokens"]} tokens {result["service_wall_s"]:.2f}s',flush=True)
        if mode=='sample_k4':
            one=first_slot_rows(result['rows'])
            replay=result|{'mode':'sample_k1','rows':one,'service_wall_s':None,'generation_wall_s':None,
                           'grading_wall_s':None,'generated_tokens':sum(r['tokens'] for r in one),'replay':True,
                           'source_mode':'sample_k4','source_sha256':modes_hash[mode]}
            atomic_json(out/'sample_k1.json',replay)
            modes_hash['sample_k1']=digest(out/'sample_k1.json')
    atomic_json(out/'summary.json',{'status':'COMPLETE','arm':args.arm,'device':engine.metadata,
                                  'setup_s':engine.setup_s,'contract_sha256':digest(out/'contract.json'),
                                  'receipt_sha256':modes_hash})
    atomic_json(progress,{'status':'COMPLETE','arm':args.arm})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('model','dev','out'):
        p.add_argument(f'--{name}',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--arm',choices=ARMS,required=True)
    run(p.parse_args())
