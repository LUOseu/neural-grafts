#!/usr/bin/env python3
"""Zero-preemption native Countdown depth/Exit scoreboard with same-pass certainty."""

import argparse
from collections import Counter,defaultdict
from contextlib import nullcontext
from importlib.metadata import version
from math import ceil,isclose
import os
from pathlib import Path
import re
from time import perf_counter
from types import SimpleNamespace

from blackbox_factorial import paired
from formal_discovery import atomic_json,digest,read_json
from turn38_countdown import GPU_UUID,MODEL_SHA,MAX_NEW,guard_gpu,score_bank,scoring
from turn39_countdown import DEV_SHA,TARGET


SLOTS=64
DECODE_SEED=390037
MODES=(('greedy_k1',1,0.),('sample_k4',4,.3),('sample_k10',10,.3))
ARMS=('base','exit32','last2','full')


def answer_onset(tokenizer,ids,text):
    last=None
    for match in re.finditer(r'<answer>.*?</answer>',text,re.DOTALL):last=match
    if last is None:return None
    target=last.start(); low,high=1,len(ids)
    while low<high:
        middle=(low+high)//2
        prefix=tokenizer.decode(ids[:middle],skip_special_tokens=True)
        if len(prefix)>target:high=middle
        else:low=middle+1
    return low-1


def certainty_comparison(rows):
    def score(row):return row['preanswer_certainty'] if row['preanswer_certainty'] is not None else float('-inf')
    ranked=sorted(rows,key=score,reverse=True)
    first=next((i+1 for i,t in enumerate(ranked) if t['official_correct']),len(ranked))
    counts=Counter(t['answer'] for t in rows if t['answer'])
    largest=max(counts.values(),default=0)
    leaders={key for key,count in counts.items() if count==largest}
    winner=next((r for r in ranked if r['answer'] in leaders),None)
    return {'certainty_tie_answer':winner['answer'] if winner else '',
            'certainty_tie_author_verified':bool(winner and winner['official_correct']),
            'certainty_tie_archival_correct':bool(winner and winner['correct']),
            'ranked_verify_first_calls':first,'ranked_verify_first_tokens':sum(t['tokens'] for t in ranked[:first])}


def verify_materialized_merge(args):
    import torch
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from turn39_checkpoint_merge import verify_overlay,PATCH
    import gc

    training=read_json(args.out/'training.json'); overlay=args.out/'merged_last2'
    proof,_=verify_overlay(overlay)
    stamp=overlay/'overlay_manifest.json'
    if proof['inputs']['adapter_tensor_sha256']!=training['arms']['last2']['checkpoint_sha256']['adapter_model.safetensors']:
        raise ValueError('Native overlay differs from the calibrated Last2-only adapter')
    receipt=args.out/'materialized_merge_kl.json'
    if receipt.exists():
        saved=read_json(receipt)
        if saved['overlay_manifest_sha256']!=digest(stamp) or not TARGET[0]<=saved['mean_kl']<=TARGET[1]:
            raise ValueError('Materialized merge proof changed or left the calibration target')
        return
    start=perf_counter(); bank_path=args.out.parent.parent/'turn39_countdown_release/training_bank.json'
    if digest(bank_path)!=training['train_bank_sha256']:
        raise ValueError('Exact materialized-merge KL audit bank changed')
    bank=read_json(bank_path)
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,device_map={'':'cuda'},
        attn_implementation='sdpa',local_files_only=True).eval()
    messages,_=scoring(args.archive_judge,args.official)
    examples=[]
    cal={r['q']:r for r in bank['calibration_questions']}
    for plan in bank['calibration_plan']:
        q,slot,positions=(plan[k] for k in ('q','slot','positions')); row=cal[q]
        prompt=tokenizer.apply_chat_template(messages(row['puzzle']),tokenize=True,add_generation_prompt=True)
        ticket=next(r for r in row['tickets'] if r['member']==slot)
        examples.append((torch.tensor([prompt+ticket['token_ids'][:max(positions)]],device='cuda'),
                         torch.tensor([len(prompt)-1+p for p in positions],device='cuda')))
    def logp(seq,index):
        hidden=model.model(input_ids=seq,use_cache=False).last_hidden_state[0,index]
        return torch.log_softmax(model.get_output_embeddings()(hidden).float(),dim=-1)
    with torch.inference_mode():
        refs=[logp(*pair).cpu() for pair in examples]
        with safe_open(overlay/PATCH,framework='pt',device='cpu') as weights:
            for name in weights.keys():model.get_submodule(name.removesuffix('.weight')).weight.copy_(weights.get_tensor(name))
        values=[]
        for i,pair in enumerate(examples):
            log=logp(*pair); values.append(float((log.exp()*(log-refs[i].cuda())).sum(-1).mean().clamp_min(0)))
    mean=sum(values)/len(values)
    atomic_json(receipt,{'status':'PASS' if TARGET[0]<=mean<=TARGET[1] else 'OUTSIDE',
        'mean_kl':mean,'per_question_kl':values,'overlay_manifest_sha256':digest(stamp),
        'calibration_plan':bank['calibration_plan'],'train_bank_sha256':digest(bank_path),
        'method':'exact stored BF16 merged tensors inserted into otherwise frozen HF Qwen, raw full vocabulary',
        'gpu_s':perf_counter()-start})
    del model,refs,examples
    gc.collect();torch.cuda.empty_cache()
    if not TARGET[0]<=mean<=TARGET[1]:
        raise ValueError('Actual staged merged checkpoint is outside the declared isolated support-KL target')


def run(args):
    import torch
    os.environ['VLLM_USE_V1']='0'
    from vllm import LLM,SamplingParams
    from vllm.lora.request import LoRARequest
    from turn39_checkpoint_merge import native_checkpoint_overlay
    from native_online_certainty import NativeCertainty
    from native_online_certainty_kernel import read_full_vocabulary

    guard_gpu(torch)
    if digest(args.dev)!=DEV_SHA or digest(args.model/'config.json')!=MODEL_SHA or version('vllm')!='0.8.5.post1':
        raise ValueError('Countdown dev-only fixed source or native V0 engine changed')
    fit=read_json(args.out/'training.json')
    if fit['status']!='COMPLETE' or fit['test_used']:
        raise ValueError('Expected three trained calibrated frozen support artifacts')
    if args.arm=='base':verify_materialized_merge(args)
    if args.arm=='last2' and read_json(args.out/'materialized_merge_kl.json')['status']!='PASS':
        raise ValueError('Merged Last2 requires measured exact in-band KL')
    root=args.out/'arms'/args.arm
    root.mkdir(parents=True,exist_ok=True)
    dev=read_json(args.dev)['dev']; messages,grade=scoring(args.archive_judge,args.official)
    path=args.out/'merged_last2' if args.arm=='last2' else args.model
    begin=perf_counter()
    overlay=native_checkpoint_overlay(path) if args.arm=='last2' else nullcontext()
    with overlay:
        engine=LLM(model=str(path),dtype='bfloat16',tensor_parallel_size=1,max_model_len=2048,
                   gpu_memory_utilization=.90,max_num_seqs=SLOTS,max_num_batched_tokens=8192,
                   enable_chunked_prefill=True,enable_prefix_caching=True,num_scheduler_steps=1,
                   disable_log_stats=True,trust_remote_code=False,enable_lora=True,
                   max_loras=1,max_lora_rank=8,lora_extra_vocab_size=256)
    tokenizer=engine.get_tokenizer()
    prompts=[{'prompt_token_ids':tokenizer.apply_chat_template(messages(row),tokenize=True,add_generation_prompt=True)} for row in dev]
    scheduler=engine.llm_engine.scheduler[0]
    cfg=engine.llm_engine.cache_config
    prompt_size=max(len(p['prompt_token_ids']) for p in prompts)
    slots=min(SLOTS,int(cfg.num_gpu_blocks*.97)//ceil((prompt_size+MAX_NEW+2)/cfg.block_size))
    if slots<1:
        raise ValueError('Common full-completion provisioning cannot support even one full request')
    scheduler.scheduler_config.max_num_seqs=slots
    for arm in ARMS:
        previous=args.out/'arms'/arm/'contract.json'
        if previous.exists() and read_json(previous)['effective_max_sequences']!=slots:
            raise ValueError('Safe effective scheduling geometry differs from the existing measured arm')
    internal=engine.llm_engine.model_executor.driver_worker.model_runner.model
    lora=None
    if args.arm=='exit32':
        path=args.out/'exit32.pt'
        if digest(path)!=fit['arms']['exit32']['checkpoint_sha256']:
            raise ValueError('Frozen Exit-only checkpoint SHA changed')
        store=torch.load(path,map_location='cpu',weights_only=True)
        a,b=store['A'].cuda().float(),store['B'].cuda().float()
        layer=internal.logits_processor; project=layer._get_logits
        def transform(hidden,lm_head,bias=None):
            logits=project(hidden,lm_head,bias).float()
            return logits+(hidden.float()@a)@b
        layer._get_logits=transform
    elif args.arm=='full':
        folder=args.out/'full'; expected=fit['arms']['full']['checkpoint_sha256']
        if any(digest(folder/name)!=sha for name,sha in expected.items()):
            raise ValueError('Official full PEFT adapter changed after its exact support calibration')
        lora=LoRARequest('turn39_countdown_full',1,str(folder))
    capture=NativeCertainty(SimpleNamespace(engine=engine),torch,read_full_vocabulary)
    args0=([{'prompt_token_ids':[40,50,60]}],SamplingParams(temperature=0,max_tokens=8))
    engine.generate(*args0,lora_request=lora,use_tqdm=False)
    start_preempt=scheduler.num_cumulative_preemption

    def execute(part,temp,observed,reference_steps=0):
        params=[SamplingParams(n=1,temperature=temp,top_p=.95 if temp else 1.,max_tokens=MAX_NEW,seed=seed) for _,_,seed in part]
        texts=[prompts[q] for q,_,_ in part]
        before=scheduler.num_cumulative_preemption
        start=perf_counter()
        if observed:
            with capture.record(reference_steps):
                outputs=engine.generate(texts,params,lora_request=lora,use_tqdm=False)
        else:
            outputs=engine.generate(texts,params,lora_request=lora,use_tqdm=False)
        gen=perf_counter()-start
        if scheduler.num_cumulative_preemption!=before or len(outputs)!=len(part):
            raise ValueError('A fixed-paired native Countdown slab preempted or failed to complete')
        rows=[]
        for (q,slot,seed),result in zip(part,outputs):
            if list(result.prompt_token_ids)!=prompts[q]['prompt_token_ids'] or len(result.outputs)!=1:
                raise ValueError('Native evaluator changed the frozen request identity')
            one,=result.outputs
            ids=list(one.token_ids)
            rows.append({'q':q,'slot':slot,'seed':seed,'source_row_id':dev[q]['source_row_id'],
                         'text':one.text,'token_ids':ids,'tokens':len(ids),'finish_reason':one.finish_reason})
        cert=capture.reconstruct(rows) if observed else None
        if observed:
            for row in rows:
                point=answer_onset(tokenizer,row['token_ids'],row['text'])
                v=row.pop('certainty_trace_fp32')
                row['preanswer_certainty']=sum(v[:point])/point if point else None
        return rows,gen,perf_counter()-start,cert

    # Paired, unscored eight-request overhead/parity measurement; not a full dev accuracy comparison.
    sentinel=[(q,0,DECODE_SEED+q) for q in range(8)]
    if engine.reset_prefix_cache() is not True:raise ValueError('Cannot isolate native timing sentinel')
    plain,plain_gen,plain_wall,_=execute(sentinel,.3,False)
    if engine.reset_prefix_cache() is not True:raise ValueError('Cannot isolate native timing sentinel')
    seen,seen_gen,seen_wall,reference=execute(sentinel,.3,True,reference_steps=4)
    identical=sum(a['token_ids']==b['token_ids'] for a,b in zip(plain,seen))
    # As with earlier large batched vLLM, equal seeds do not imply token-identical second passes.
    # Timing overhead is always reported alongside actual draw identity and token totals.
    contract={'arm':args.arm,'dev_sha256':DEV_SHA,'training_sha256':digest(args.out/'training.json'),'gpu_uuid':GPU_UUID,
          'vllm':version('vllm'),'effective_max_sequences':slots,'gpu_kv_blocks':cfg.num_gpu_blocks,
          'temperature':.3,'top_p':.95,'cap':MAX_NEW,'decode_seed':DECODE_SEED,'test_used':False,
          'model_path':str(path),'runtime':'same physical GPU0, native V0 BF16, identical validated request slabs',
          'checkpoint_kind':{'base':'unmodified','exit32':'unmerged FP32 exit correction',
          'last2':'physically merged BF16 overlay','full':'official PEFT unmerged native LoRARequest'}[args.arm],
          'setup_and_sentinel_gpu_s':perf_counter()-begin,
          'certainty_sentinel':{'tickets':len(sentinel),'same_token_ids':identical,
            'plain_generation_s':plain_gen,'same_pass_generation_s':seen_gen,'plain_service_s':plain_wall,
            'same_pass_service_s':seen_wall,'plain_tokens':sum(r['tokens'] for r in plain),
            'same_pass_tokens':sum(r['tokens'] for r in seen),'fp32_reference':reference}}
    if (root/'contract.json').exists():
        raise ValueError('Use an isolated result directory for rerunning a measured arm')
    atomic_json(root/'contract.json',contract)
    ledger={}
    for mode,k,temp in MODES:
        if engine.reset_prefix_cache() is not True:raise ValueError('Cannot isolate matched native mode cache')
        paths=[(q,slot,DECODE_SEED+4096*slot+q) for q in range(64) for slot in range(k)]
        begin=perf_counter(); raw=[]; gen_s=0.; observed=0
        for at in range(0,len(paths),slots):
            rows,elapsed,_,trace=execute(paths[at:at+slots],temp,True)
            raw.extend(rows);gen_s+=elapsed;observed+=trace['captured_decode_tokens']
            atomic_json(args.out/'status.json',{'status':'EVAL','arm':args.arm,'mode':mode,
                        'decoded':len(raw),'tickets':len(paths)})
        service=perf_counter()-begin
        by_q=defaultdict(list)
        for row in raw:
            row.update(grade(row['text'],dev[row['q']]))
            by_q[row['q']].append(row)
        qrows=[score_bank(by_q[q])|certainty_comparison(by_q[q])|{'q':q,'source_row_id':dev[q]['source_row_id']} for q in range(64)]
        tokens=sum(r['tokens'] for r in raw)
        if observed!=tokens or scheduler.num_cumulative_preemption!=start_preempt:
            raise ValueError('Same-pass certainty did not cover every committed decode token without preemptions')
        file=root/f'{mode}.json'
        atomic_json(file,{'rows':raw,'questions':qrows,'status':'COMPLETE','arm':args.arm,'mode':mode,
            'generated_tokens':tokens,'generation_wall_s':gen_s,'service_wall_s':service,'preemptions':0,
            'certainty_tokens_aligned':observed})
        ledger[mode]={'receipt_sha256':digest(file),'service_wall_s':service,'generated_tokens':tokens,
                    'uniform_accuracy':sum(q['winner_correct'] for q in qrows)/64,
                    'official_coverage':sum(q['official_verified_coverage'] for q in qrows)/64,
                    'certainty_tie_author_accuracy':sum(q['certainty_tie_author_verified'] for q in qrows)/64,
                    'native_preemptions':0}
        print(args.arm,mode,ledger[mode],flush=True)
    atomic_json(root/'summary.json',{'status':'COMPLETE','contract_sha256':digest(root/'contract.json'),'modes':ledger})


def summarize(args):
    all_arms={}; contracts={}; dev=read_json(args.dev)['dev']
    if digest(args.dev)!=DEV_SHA:raise ValueError('Wrong isolated dev export for audit')
    for arm in ARMS:
        root=args.out/'arms'/arm; done=read_json(root/'summary.json'); contract=read_json(root/'contract.json')
        if digest(root/'contract.json')!=done['contract_sha256'] or done['status']!='COMPLETE' or contract['dev_sha256']!=DEV_SHA:
            raise ValueError('Native arm completion is missing or detached from provenance')
        values={}
        for mode,k,_ in MODES:
            file=root/f'{mode}.json'; stamp=done['modes'][mode]
            if digest(file)!=stamp['receipt_sha256']:raise ValueError('Arm receipt changed')
            rec=read_json(file)
            expected=[(q,slot,DECODE_SEED+4096*slot+q,dev[q]['source_row_id']) for q in range(64) for slot in range(k)]
            if rec['preemptions'] or [(r['q'],r['slot'],r['seed'],r['source_row_id']) for r in rec['rows']]!=expected:
                raise ValueError('Native test confirms neither zero preemption nor exact same seeded question grid')
            values[mode]=rec
        all_arms[arm]=values;contracts[arm]=contract
    result={}
    for mode,_,_ in MODES:
        x={}
        for arm in ARMS:
            rec=all_arms[arm][mode]; q=rec['questions']; b=all_arms['base'][mode]['questions']
            x[arm]={'archival_uniform_pct':100*sum(t['winner_correct'] for t in q)/64,
                    'official_coverage_pct':100*sum(t['official_verified_coverage'] for t in q)/64,
                    'certainty_tie_official_pct':100*sum(t['certainty_tie_author_verified'] for t in q)/64,
                    'verify_first_calls_offline':sum(t['official_verify_first_calls'] for t in q)/64,
                    'certainty_ranked_verify_calls_offline':sum(t['ranked_verify_first_calls'] for t in q)/64,
                    'verify_first_tokens_offline':sum(t['official_verify_first_tokens'] for t in q),
                    'certainty_ranked_verify_tokens_offline':sum(t['ranked_verify_first_tokens'] for t in q),
                    'generated_tokens':rec['generated_tokens'],'service_wall_s':rec['service_wall_s'],
                    'preemptions':rec['preemptions'],'paired_author_coverage_minus_base':paired(
                       [t['official_verified_coverage'] for t in q],[t['official_verified_coverage'] for t in b]),
                    'receipt_sha256':digest(args.out/'arms'/arm/f'{mode}.json')}
        result[mode]=x
    final={'status':'COMPLETE','test_used':False,'calibration_proof':read_json(args.out/'training.json'),
           'materialized_merge':read_json(args.out/'materialized_merge_kl.json'),'native_contracts':contracts,
           'modes':result,'timing_scope':'measured complete native batch plus same-pass certainty; verify reorder is offline replay'}
    atomic_json(args.out/'summary.json',final)
    atomic_json(args.out/'status.json',{'status':'COMPLETE'})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('out','model','archive-judge','official','dev'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--arm',choices=(*ARMS,'summarize'),required=True)
    args=p.parse_args()
    (summarize if args.arm=='summarize' else run)(args)


if __name__=='__main__':main()
