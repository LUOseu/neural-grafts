#!/usr/bin/env python3
"""One-card dev64 quality matrix with an evaluation-only native exit projection."""

import argparse
from importlib.metadata import version
import os
from pathlib import Path
from time import perf_counter

from formal_discovery import atomic_json, digest, read_json
from level5_synthesis_race import prompt_record
from math_pilot_data import boxed_answer, grade, symbolic_module
from turn37_data import DEV_SHA, MODEL_SHA
from turn37_deveval import ARMS, DECODE_SEED, LIMIT, TEMPERATURE, TOP_P, make_tickets

UUIDS = {0:'GPU-a535ac68-03b5-16cc-fa14-2f83d50c8a0a',1:'GPU-dc3a1e64-31d9-7119-f292-487343d1fa33'}


def arm_modes(arm,deep_probe=False):
    if deep_probe:
        if arm!='dpo':
            raise ValueError('Post-selection depth probe is reserved for the measured Exit-DPO lead')
        return [('sample_k8',False,8),('sample_k12',False,12)]
    batches=[('greedy_k1',True,1),('sample_k1',False,1),('sample_k4',False,4)]
    return batches+[('sample_k8',False,8),('sample_k12',False,12)] if arm=='base' else batches


class NativeEvaluator:
    def __init__(self,args,questions):
        os.environ['VLLM_USE_V1']='0'
        import torch
        from vllm import LLM,SamplingParams
        if (torch.cuda.device_count()!=1 or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(args.gpu)
                or f'GPU-{torch.cuda.get_device_properties(0).uuid}'!=UUIDS[args.gpu]):
            raise ValueError('Expected the physically leased BKS RTX 3090')
        if version('vllm')!='0.8.5.post1' or digest(args.model/'config.json')!=MODEL_SHA:
            raise ValueError('Native eval requires the frozen Qwen checkpoint and vLLM version')
        symbolic_module()
        self.torch,self.params,self.questions=torch,SamplingParams,questions
        self.metadata={'device':torch.cuda.get_device_name(0),'gpu_uuid':UUIDS[args.gpu],'torch':torch.__version__,
                       'vllm':version('vllm'),'transformers':version('transformers'),
                       'vllm_engine':'V0','max_num_seqs':128,'temperature':TEMPERATURE,
                       'top_p':TOP_P,'max_tokens':LIMIT,'lora_runtime':'enabled for every arm'}
        start=perf_counter()
        self.native=LLM(model=str(args.model),dtype='bfloat16',tensor_parallel_size=1,max_model_len=4096,
                        gpu_memory_utilization=.80,max_num_seqs=128,max_num_batched_tokens=8192,
                        enable_prefix_caching=True,enable_chunked_prefill=True,num_scheduler_steps=1,
                        disable_log_stats=True,trust_remote_code=False,enable_lora=True,max_loras=1,
                        max_lora_rank=8,lora_extra_vocab_size=256)
        self.tokenizer=self.native.get_tokenizer()
        self.prompts=[self.template(q['messages']) for q in questions]
        self.internal=self.native.llm_engine.model_executor.driver_worker.model_runner.model
        self.head=self.internal.logits_processor
        self.original_projection=self.head._get_logits
        self.dim=self.internal.config.hidden_size
        self.vocab=self.internal.config.vocab_size
        self.active=None
        self.lora_request=None
        self.zero_floor_calls=0

        def transform(hidden,lm_head,embedding_bias=None):
            raw = self.original_projection(hidden,lm_head,embedding_bias)
            if self.active is None:
                return raw
            if raw is None or raw.shape[-1]<self.vocab:
                raise ValueError('Native logits do not match the trainable output vocabulary')
            kind,a,b=self.active
            logits=raw.float()
            original=logits[...,:self.vocab]
            result=original+a if kind=='bias' else original+((hidden.float()@a)@b)
            if logits.shape[-1]>self.vocab:
                result=torch.cat((result,logits[...,self.vocab:]),dim=-1)
            if kind=='zero':
                self.zero_floor_calls+=1
                if not torch.equal(result,logits):
                    raise ValueError('The zero rank update changed raw sampler logits')
            return result

        self.head._get_logits=transform
        self.zero = ('zero',torch.zeros((self.dim,32),device='cuda',dtype=torch.float32),
                     torch.zeros((32,self.vocab),device='cuda',dtype=torch.float32))
        self.setup_s=perf_counter()-start
        warm=self.template([{'role':'user','content':'Reply with OK.'}])
        self.native.generate([prompt_record(warm)],self.params(temperature=0,max_tokens=8),use_tqdm=False)
        self.warmup_s=perf_counter()-start-self.setup_s

    def template(self,messages):
        prompt=self.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        ids=list(self.tokenizer.encode(prompt,add_special_tokens=False))
        if len(ids)+LIMIT>4096:
            raise ValueError('The frozen dev prompt exceeds its common context cap')
        return ids

    def reset(self):
        if self.native.reset_prefix_cache() is not True:
            raise ValueError('Could not isolate the next native batch cache state')

    def deploy(self,arm,path):
        self.active,self.lora_request=None,None
        if arm=='base':
            return {'kind':'base'}
        if arm=='peft':
            from vllm.lora.request import LoRARequest
            config=read_json(path/'adapter_config.json')
            if config['peft_type']!='LORA' or config['r']!=8 or set(config['target_modules'])!={'q_proj','v_proj'}:
                raise ValueError('The PEFT depth reference does not match the frozen official rank8 export')
            self.lora_request=LoRARequest('turn37_official_peft',1,str(path))
            return {'kind':'peft','adapter_sha256':{f.name:digest(f) for f in sorted(path.glob('*'))
                                                   if f.is_file() and f.suffix in ('.json','.safetensors')}}
        ckpt=self.torch.load(path,weights_only=True,map_location='cpu')
        if arm=='rank0_rft':
            tensor=ckpt['bias'].cuda().float()
            if ckpt['kind']!='bias' or tensor.shape!=(self.vocab,) or not tensor.isfinite().all():
                raise ValueError('Invalid bias-only checkpoint')
            self.active=('bias',tensor,None)
            neutral=not bool(tensor.count_nonzero().item())
        else:
            a,b=ckpt['A'].cuda().float(),ckpt['B'].cuda().float()
            if (ckpt['kind']!='rank' or a.shape!=(self.dim,32) or b.shape!=(32,self.vocab)
                    or not a.isfinite().all() or not b.isfinite().all()):
                raise ValueError('Invalid rank32 exit checkpoint')
            self.active=('rank',a,b)
            neutral=not bool(b.count_nonzero().item())
        return {'kind':ckpt['kind'],'checkpoint_sha256':digest(path),'exact_zero_head':neutral}

    def collect(self,arm,mode,greedy,k,limit=LIMIT,smoke=False):
        self.reset()
        wanted=make_tickets(4 if smoke else len(self.questions),k)
        prompts=[prompt_record(self.prompts[q]) for q,_,_ in wanted]
        params=[self.params(n=1,temperature=0.0 if greedy else TEMPERATURE,
                            top_p=1.0 if greedy else TOP_P,max_tokens=limit,seed=seed)
                for _,_,seed in wanted]
        start=perf_counter()
        received=self.native.generate(prompts,params,lora_request=self.lora_request,use_tqdm=False)
        gen=perf_counter()-start
        rows=[]
        if len(received)!=len(wanted):
            raise ValueError('The native output is incomplete')
        for result,(q,slot,seed) in zip(received,wanted):
            if list(result.prompt_token_ids)!=self.prompts[q] or len(result.outputs)!=1:
                raise ValueError('The native sampler changed requested prompt or slot inventory')
            one,=result.outputs
            ids=list(one.token_ids)
            rows.append({'q':q,'slot':slot,'seed':seed,'source_row_id':self.questions[q]['source_row_id'],
                         'token_ids':ids,'tokens':len(ids),'text':one.text,'finish_reason':one.finish_reason,
                         'has_boxed':bool(boxed_answer(one.text))})
        wall=perf_counter()-start
        grade_start=perf_counter()
        if not smoke:
            for row in rows:
                add=grade(row['text'],self.questions[row['q']])
                row.update(answer=add['normalized_key'],correct=add['normalized_correct'],
                           strict_answer=add['strict_answer'],strict_correct=add['strict_correct'],
                           strict_format=bool(add['strict_answer']))
        return {'arm':arm,'mode':mode,'question_count':len(self.questions),'rows':rows,
                'generation_wall_s':gen,'service_wall_s':wall,
                'grading_wall_s':perf_counter()-grade_start,'replay':False,
                'generated_tokens':sum(r['tokens'] for r in rows)}


def run(args):
    if (args.gpu!=1 and not args.smoke_only) or digest(args.dev)!=DEV_SHA:
        raise ValueError('Only the frozen dev64 can be evaluated and only the primary GPU1 scores')
    dev=read_json(args.dev)
    questions=dev['dev']
    if set(dev)!={'dev','provenance'} or len(questions)!=64:
        raise ValueError('Expected standalone dev64 manifest')
    engine=NativeEvaluator(args,questions)
    test=[]
    for greedy in (True,False):
        engine.active=None
        before=engine.collect('base','smoke',greedy,2,limit=96,smoke=True)['rows']
        engine.active=engine.zero
        after=engine.collect('base','smoke',greedy,2,limit=96,smoke=True)['rows']
        if [r['token_ids'] for r in before]!=[r['token_ids'] for r in after]:
            raise ValueError('Native B=0 failed to reproduce the same seeded token sequences')
        test.append({'greedy':greedy,'identical_sequences':len(before),'committed_tokens':sum(r['tokens'] for r in before)})
    engine.active=None
    atomic_json(args.out/'preflight'/f'{args.arm}_gpu{args.gpu}.json',{'status':'PASS','logit_rows_checks':engine.zero_floor_calls,'modes':test,
                                             'model':engine.metadata,'no_test_access':True})
    if args.smoke_only:
        return
    arm=args.arm
    if arm!='base' and (args.checkpoint is None or args.training_summary is None):
        raise ValueError('Trained arm requires an immutable support training receipt and checkpoint')
    out=args.out/'arms'/arm
    if out.exists():
        raise ValueError('Use an isolated repeat directory for repeated measured arm')
    out.mkdir(parents=True)
    details=engine.deploy(arm,args.checkpoint)
    modes=arm_modes(arm,args.deep_probe)
    atomic_json(out/'contract.json',{'dev_sha256':DEV_SHA,'arm':arm,'seed':DECODE_SEED,
                  'k_modes':[row[0] for row in modes],'decoding':'vLLM 0.8.5.post1 V0 BF16, full nucleus actual native samples',
                  'sample_k1':'independent', 'post_dev_selection_probe':args.deep_probe, 'grade_excluded_from_service_wall':True,'locked_loaded':False,
                  'checkpoint_path':str(args.checkpoint) if args.checkpoint else None,
                  'checkpoint_sha256':details.get('checkpoint_sha256'),'adapter_sha256':details.get('adapter_sha256'),
                  'training_summary_sha256':digest(args.training_summary) if args.training_summary else None,
                  'exact_zero_head':details.get('exact_zero_head'), 'model_load_s':engine.setup_s,
                  'runner_sha256':digest(__file__)})
    modes_hash={}
    for mode,greedy,k in modes:
        atomic_json(out/'progress.json',{'status':'RUNNING','arm':arm,'mode':mode,'finished':list(modes_hash)})
        result=engine.collect(arm,mode,greedy,k)
        path=out/f'{mode}.json'
        atomic_json(path,result)
        modes_hash[mode]=digest(path)
        print(f'{arm} {mode} {result["generated_tokens"]} tokens {result["service_wall_s"]:.2f}s',flush=True)
    atomic_json(out/'summary.json',{'status':'COMPLETE','arm':arm,'device':engine.metadata,
                                  'setup_s':engine.setup_s,'warmup_s':engine.warmup_s,
                                  'contract_sha256':digest(out/'contract.json'),'receipt_sha256':modes_hash})
    atomic_json(out/'progress.json',{'status':'COMPLETE','arm':arm})


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('model','dev','out'):
        p.add_argument(f'--{name}',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--training-summary',type=Path)
    p.add_argument('--arm',choices=ARMS,required=True)
    p.add_argument('--gpu',type=int,choices=UUIDS,default=1)
    p.add_argument('--smoke-only',action='store_true')
    p.add_argument('--deep-probe',action='store_true')
    run(p.parse_args())
