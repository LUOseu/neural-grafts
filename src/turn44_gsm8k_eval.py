#!/usr/bin/env python3
"""Same-card Dev64 GSM8K native vLLM evaluation and paired receipt audit."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from importlib.metadata import version
from math import ceil
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from formal_discovery import atomic_json, digest, read_json
from turn44_gsm8k_data import OFFICIAL_SHA, grade, load_panel, official_scorer


DEV_SHA = 'fef986dce14cb4b8f88e91d6896b839ab32f0343bf9fed3ad737ef288ae5fef4'
CAP = 1024
PRIMARY = 370633
SECONDARY = 390729
CELLS = tuple((seed,k,temp) for seed, modes in (
    (PRIMARY, ((1,0.), (4,.6), (8,.6))), (SECONDARY, ((4,.6), (8,.6))),
) for k,temp in modes)
ARMS = ('base','top8_step012','top8_step024','last2_step024')


def slab_identity(seed, k):
    return [(q,slot,seed+4096*slot+q) for q in range(64) for slot in range(k)]


def answer_onset(tokenizer, ids, text):
    point = text.rfind('####')
    if point < 0 or not ids:
        return 0
    low, high = 1, len(ids)
    while low < high:
        mid = (low+high)//2
        if len(tokenizer.decode(ids[:mid],skip_special_tokens=True)) > point:
            high = mid
        else:
            low = mid + 1
    return low - 1


def scores(rows):
    def winner(answer, flag, tie):
        counts = Counter(r[answer] for r in rows if r[answer])
        count = max(counts.values(),default=0)
        leaders = {a for a,n in counts.items() if n==count}
        chosen = next((r for r in tie if r[answer] in leaders), None)
        return bool(chosen and chosen[flag])

    ranked = sorted(rows,key=lambda r: r['preanswer_certainty'] if r['preanswer_certainty'] is not None else float('-inf'),reverse=True)
    return {'canonical_plurality_correct':winner('answer','correct',rows),
            'strict_plurality_correct':winner('strict_answer','strict_correct',rows),
            'canonical_certainty_tie_correct':winner('answer','correct',ranked),
            'strict_certainty_tie_correct':winner('strict_answer','strict_correct',ranked),
            'canonical_coverage':any(r['correct'] for r in rows),
            'strict_coverage':any(r['strict_correct'] for r in rows),
            'length_tickets':sum(r['finish_reason']=='length' for r in rows)}


def evaluate(args):
    os.environ['VLLM_USE_V1'] = '0'
    import torch
    from vllm import LLM, SamplingParams
    from native_online_certainty import NativeCertainty
    from native_online_certainty_kernel import read_full_vocabulary
    from turn40_checkpoint_merge import native_checkpoint_overlay
    from turn40_countdown_eval import guard_gpu
    from turn38_countdown import MODEL_SHA, TOKENIZER_SHA

    guard_gpu(args.gpu_uuid)
    dev = load_panel(args.dev,DEV_SHA,'gsm8k','dev')
    if (version('vllm')!='0.8.5.post1' or digest(args.model/'config.json')!=MODEL_SHA
            or digest(args.model/'tokenizer.json')!=TOKENIZER_SHA):
        raise ValueError('Wrong native vLLM, model, or tokenizer')
    if (args.arm=='base') != (args.merged is None):
        raise ValueError('Every learned arm requires a physical overlay')
    scorer = official_scorer(args.official)
    args.out.mkdir(parents=True,exist_ok=False)
    start = perf_counter()
    overlay = None
    if args.merged:
        mark = args.merged / 'overlay_manifest.json'
        proof = read_json(mark)
        overlay = {'manifest_sha256':digest(mark),'derived_sha256':proof['derived_sha256'],
                   'adapter_tensor_sha256':proof['inputs']['adapter_tensor_sha256'],
                   'layers':proof['inputs']['layers']}
    with native_checkpoint_overlay(args.merged) if args.merged else nullcontext():
        engine = LLM(model=str(args.merged or args.model),dtype='bfloat16',tensor_parallel_size=1,max_model_len=2048,
                     gpu_memory_utilization=.90,max_num_seqs=64,max_num_batched_tokens=8192,
                     enable_chunked_prefill=True,enable_prefix_caching=True,num_scheduler_steps=1,
                     disable_log_stats=True,trust_remote_code=False,enable_lora=False)
    tokenizer = engine.get_tokenizer()
    prompts = [{'prompt_token_ids':tokenizer.apply_chat_template(q['messages'],tokenize=True,add_generation_prompt=True)} for q in dev]
    scheduler = engine.llm_engine.scheduler[0]
    cfg = engine.llm_engine.cache_config
    worst = max(len(p['prompt_token_ids']) for p in prompts)
    if int(cfg.num_gpu_blocks*.97)//ceil((worst+CAP+2)/cfg.block_size)<64:
        raise ValueError('Native vLLM cannot maintain the declared common 64-sequence geometry')
    engine.generate([{'prompt_token_ids':[40,50,60]}],SamplingParams(temperature=0,max_tokens=8),use_tqdm=False)
    engine_setup_s = perf_counter() - start
    certainty = NativeCertainty(SimpleNamespace(engine=engine),torch,read_full_vocabulary)

    def run_slab(part, temp, observe, *, cap=CAP, reference_steps=0):
        before = scheduler.num_cumulative_preemption
        params = [SamplingParams(n=1,temperature=temp,top_p=.95 if temp else 1.,max_tokens=cap,seed=s) for _,_,s in part]
        start = perf_counter()
        with certainty.record(reference_steps) if observe else nullcontext():
            replies = engine.generate([prompts[q] for q,_,_ in part],params,use_tqdm=False)
        generation_s = perf_counter()-start
        if scheduler.num_cumulative_preemption!=before or len(replies)!=len(part):
            raise ValueError('The declared GSM8K batch had a scheduler preemption or missing reply')
        rows = []
        for (q,slot,seed),r in zip(part,replies):
            if list(r.prompt_token_ids)!=prompts[q]['prompt_token_ids'] or len(r.outputs)!=1:
                raise ValueError('Native GSM8K reply was reassigned to another ticket')
            one, = r.outputs
            ids = list(one.token_ids)
            rows.append({'q':q,'slot':slot,'seed':seed,'source_row_id':dev[q]['source_row_id'],
                         'text':one.text,'token_ids':ids,'tokens':len(ids),'finish_reason':one.finish_reason})
        check = certainty.reconstruct(rows) if observe else None
        if check is not None:
            if check['vocab_size']!=152064 or check['captured_decode_tokens']!=sum(r['tokens'] for r in rows):
                raise ValueError('Triton did not cover the actual native committed vocabulary and tokens')
            for row in rows:
                trace = row['certainty_trace_fp32']
                point = answer_onset(tokenizer,row['token_ids'],row['text'])
                row['preanswer_tokens'] = point
                row['preanswer_certainty'] = sum(trace[:point])/point if point else None
        return rows,generation_s,perf_counter()-start,check

    sentinel = slab_identity(PRIMARY,1)[:8]
    def reset():
        if engine.reset_prefix_cache() is not True:
            raise ValueError('Unable to isolate fixed vLLM prefix-cache state')

    reset()
    _,_,_,fp32 = run_slab(sentinel,.6,True,cap=8,reference_steps=4)
    reset()
    plain,_,t_plain,_ = run_slab(sentinel,.6,False)
    reset()
    observed,_,t_observed,proof = run_slab(sentinel,.6,True)
    parity = sum(a['token_ids']==b['token_ids'] for a,b in zip(plain,observed))
    if parity!=len(sentinel):
        raise ValueError('GSM8K native observer parity check failed')

    contract = {'task':'gsm8k','arm':args.arm,'test_used':False,'dev_sha256':DEV_SHA,'official_scorer_sha256':OFFICIAL_SHA,
                'model_sha256':MODEL_SHA,'tokenizer_sha256':TOKENIZER_SHA,'gpu_uuid':args.gpu_uuid,
                'vllm':version('vllm'),'backend':'native V0 BF16','max_sequences':64,'cap':CAP,'cells':CELLS,
                'merge':overlay,'engine_setup_s':engine_setup_s,'native_lora':False,'kv_blocks':cfg.num_gpu_blocks,
                'certainty':'mean original-vocabulary KL(U||p) before the last #### marker',
                'telemetry_check':{'tickets':len(sentinel),'identical_token_lists':parity,'plain_s':t_plain,
                    'observed_s':t_observed,'observed_tokens':proof['captured_decode_tokens'],'fp32_reference':fp32}}
    atomic_json(args.out/'contract.json',contract)
    by_cell = {}
    for seed,k,temp in CELLS:
        reset()
        before = scheduler.num_cumulative_preemption
        plan = slab_identity(seed,k)
        clock = perf_counter()
        raw, generate_s, committed = [], 0., 0
        for offset in range(0,len(plan),64):
            rows,seconds,_,trace = run_slab(plan[offset:offset+64],temp,True)
            raw.extend(rows)
            generate_s += seconds
            committed += trace['captured_decode_tokens']
            atomic_json(args.out/'progress.json',{'status':'EVAL','seed':seed,'k':k,'decoded':len(raw),'planned':len(plan)})
        token_total = sum(r['tokens'] for r in raw)
        if before!=scheduler.num_cumulative_preemption or committed!=token_total:
            raise ValueError('GSM8K cell failed its preemption or telemetry gate')
        by_q = defaultdict(list)
        for r in raw:
            r.update(grade(scorer,r['text'],dev[r['q']]))
            by_q[r['q']].append(r)
        questions = [scores(by_q[q]) | {'q':q,'source_row_id':dev[q]['source_row_id']} for q in range(64)]
        service_s = perf_counter()-clock
        file = args.out/f'seed_{seed}_k{k}.json'
        atomic_json(file,{'status':'COMPLETE','arm':args.arm,'seed':seed,'k':k,'temperature':temp,'rows':raw,'questions':questions,
                          'preemptions':0,'generated_tokens':token_total,'certainty_committed_tokens':committed,
                          'generation_wall_s':generate_s,'service_wall_s':service_s})
        by_cell[file.name] = digest(file)
    atomic_json(args.out/'summary.json',{'status':'COMPLETE','contract_sha256':digest(args.out/'contract.json'),'cells':by_cell})
    atomic_json(args.out/'progress.json',{'status':'COMPLETE'})


def audit(args):
    from blackbox_factorial import paired

    dev = load_panel(args.dev,DEV_SHA,'gsm8k','dev')
    scorer = official_scorer(args.official)
    arms = {}
    for arm in ARMS:
        path = args.out/arm
        if not (path/'summary.json').is_file():
            continue
        summary, contract = read_json(path/'summary.json'), read_json(path/'contract.json')
        if (summary['status']!='COMPLETE' or digest(path/'contract.json')!=summary['contract_sha256']
                or contract['arm']!=arm or contract['test_used'] or contract['gpu_uuid']!=args.gpu_uuid
                or contract['dev_sha256']!=DEV_SHA or contract['official_scorer_sha256']!=OFFICIAL_SHA):
            raise ValueError('GSM8K evaluation audit found incompatible provenance')
        arms[arm] = {'contract':contract,'cells':{}}
        for seed,k,temp in CELLS:
            name = f'seed_{seed}_k{k}.json'
            source = path/name
            if digest(source)!=summary['cells'][name]:
                raise ValueError('GSM8K dev receipt hash mismatch')
            r = read_json(source)
            if (r['preemptions'] or r['temperature']!=temp
                    or [(q['q'],q['slot'],q['seed']) for q in r['rows']]!=slab_identity(seed,k)
                    or r['certainty_committed_tokens']!=sum(len(q['certainty_trace_fp32']) for q in r['rows'])):
                raise ValueError('GSM8K receipt fails native workload integrity')
            by_q = defaultdict(list)
            for q in r['rows']:
                question = dev[q['q']]
                if q['source_row_id']!=question['source_row_id'] or any(q[t]!=v for t,v in grade(scorer,q['text'],question).items()):
                    raise ValueError('A raw GSM8K answer contradicts its scorer receipt')
                by_q[q['q']].append(q)
            expected = [scores(by_q[q]) | {'q':q,'source_row_id':dev[q]['source_row_id']} for q in range(64)]
            if expected!=r['questions']:
                raise ValueError('Question votes do not reproduce from raw GSM8K completions')
            metrics = {field:100*sum(q[field] for q in expected)/64 for field in expected[0]
                       if field.endswith(('correct','coverage'))}
            metrics['truncated_tickets'] = sum(q['length_tickets'] for q in expected)
            arms[arm]['cells'][name] = {'score_pct':metrics,'question_rows':expected,'receipt_sha256':digest(source),
                                       'generated_tokens':r['generated_tokens'],'service_wall_s':r['service_wall_s'],
                                       'preemptions':r['preemptions']}
    if 'base' not in arms:
        raise ValueError('The paired GSM8K audit requires its same-GPU base')
    base = arms['base']['cells']
    for arm,result in arms.items():
        if arm=='base':
            continue
        for name,values in result['cells'].items():
            value = lambda rows,key: [x[key] for x in rows]
            values['paired_vs_base'] = {k:paired(value(values['question_rows'],k),value(base[name]['question_rows'],k))
                                         for k in ('canonical_plurality_correct','strict_plurality_correct','canonical_coverage')}
    atomic_json(args.out/'audited_summary.json',{'status':'COMPLETE','task':'gsm8k','test_used':False,
                                                'primary_metric':'canonical plurality accuracy','arms':arms})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('model','dev','official','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--gpu-uuid',required=True)
    p.add_argument('--arm',required=True,choices=(*ARMS,'audit'))
    p.add_argument('--merged',type=Path)
    a = p.parse_args()
    (audit if a.arm=='audit' else evaluate)(a)
