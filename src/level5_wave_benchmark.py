#!/usr/bin/env python3
"""Matched-ticket MATH L5 dev A/B of vLLM wave scheduling and exact retirement."""

import argparse
import fcntl
import importlib.metadata
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from batched_wave_replay import winner
from formal_discovery import atomic_json, digest, read_json
from math_pilot_data import grade

ARMS=('base_k4','base_k8','base_k12','fixed4_plus4','certified_k6')
ALL_ARMS=(*ARMS,'base_k6_reference')
HORIZON=6


def assignments(questions,start,end):
    return [(slot,q) for q in questions for slot in range(start,end)]


def request_seed(seed,q,slot):
    if not 0 <= q < 4096 or slot<0:
        raise ValueError('Cannot represent request identity in frozen seed schedule')
    result=seed+4096*slot+q
    if not 0<=result<2**31:
        raise ValueError('Per-request seed is outside the portable signed 32-bit range')
    return result


def certificate(bank,horizon=HORIZON):
    answers={}
    for row in bank:
        word=row['answer']
        if word:
            answers[word]=answers.get(word,0)+1
    masses=sorted(answers.values(),reverse=True)
    return bool(masses and masses[0]-(masses[1] if len(masses)>1 else 0)>horizon-len(bank))


class Engine:
    def __init__(self,args,questions):
        # V0 0.8.5 has a native local scheduler and explicit per-request RNG.
        # Set before importing vLLM, then still require token identity in audit.
        os.environ['VLLM_USE_V1']='0'
        import torch
        from vllm import LLM, SamplingParams

        if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
            raise ValueError('The benchmark requires one isolated CUDA device')
        self.params=SamplingParams
        self.questions=questions
        self.args=args
        start=perf_counter()
        self.engine=LLM(model=str(args.model),dtype='bfloat16',tensor_parallel_size=1,
                        max_model_len=args.max_model_len,gpu_memory_utilization=args.gpu_memory_utilization,
                        max_num_seqs=args.max_num_seqs,max_num_batched_tokens=args.max_num_batched_tokens,
                        enable_prefix_caching=False,enable_chunked_prefill=True,num_scheduler_steps=1,
                        disable_log_stats=True,trust_remote_code=False)
        self.steps=[]
        schedulers=getattr(self.engine.llm_engine,'scheduler',None)
        if not schedulers or len(schedulers)!=1:
            raise ValueError('Expected pinned single-GPU vLLM V0 scheduler for actual batch telemetry')
        scheduler=schedulers[0]
        native_schedule=scheduler.schedule

        def record_native_scheduled_batch():
            result=native_schedule()
            native=result[1]
            self.steps.append((len(native.scheduled_seq_groups),native.num_prefill_groups,
                               native.num_batched_tokens,native.running_queue_size,native.preempted))
            return result

        scheduler.schedule=record_native_scheduled_batch
        tok=self.engine.get_tokenizer()
        self.prompts=[tok.apply_chat_template(row['messages'],tokenize=False,add_generation_prompt=True)
                      for row in questions]
        if max(len(tok.encode(p,add_special_tokens=False)) for p in self.prompts)+args.limit>args.max_model_len:
            raise ValueError('The frozen prompts plus generation limit exceed max-model-len')
        self.initialization_wall_s=perf_counter()-start
        self.metadata={'vllm':importlib.metadata.version('vllm'),'torch':torch.__version__,
                       'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),
                       'vllm_use_v1':os.environ.get('VLLM_USE_V1'),
                       'vllm_batch_invariant':os.environ.get('VLLM_BATCH_INVARIANT')}

    def run(self,wanted):
        if not wanted:
            raise ValueError('Empty wave must fall back to zero dispatch')
        prompts=[self.prompts[q] for _,q in wanted]
        params=[self.params(n=1,temperature=self.args.temperature,top_p=self.args.top_p,max_tokens=self.args.limit,
                            seed=request_seed(self.args.seed,q,slot)) for slot,q in wanted]
        self.steps.clear()
        begin=perf_counter()
        outputs=self.engine.generate(prompts,params,use_tqdm=False)
        engine_wall=perf_counter()-begin
        if len(outputs)!=len(wanted):
            raise ValueError('Native vLLM changed request cardinality')
        if not any(step[0]>0 for step in self.steps):
            raise ValueError('Native nonempty waves did not expose actual scheduler decisions')
        rows=[]
        for out,(slot,q),prompt in zip(outputs,wanted,prompts):
            # LLM.generate documents input order. Reject a prompt mismatch rather than attach
            # scores to wrong IDs if an engine changes that behavior.
            if out.prompt is not None and out.prompt!=prompt:
                raise ValueError('Native vLLM returned a result for a different prompt')
            if len(out.outputs)!=1 or out.prompt_token_ids is None:
                raise ValueError('Expected one decoded trajectory per native request')
            sampled=out.outputs[0]
            score=grade(sampled.text,self.questions[q])
            tokens=list(sampled.token_ids)
            native_metrics=getattr(out,'metrics',None)
            arrival=getattr(native_metrics,'arrival_time',None)
            finished=getattr(native_metrics,'finished_time',None)
            measured_latency=finished-arrival if arrival is not None and finished is not None else None
            rows.append({'slot':slot,'q':q,'seed':request_seed(self.args.seed,q,slot),
                'text':sampled.text,'answer':score['normalized_key'],'correct':score['normalized_correct'],
                'strict_answer':score['strict_answer'],'strict_correct':score['strict_correct'],
                'tokens':len(tokens),'token_ids':tokens,'prompt_tokens':len(out.prompt_token_ids),
                'finish_reason':sampled.finish_reason,'native_request_wall_s':measured_latency})
        return rows,engine_wall,perf_counter()-begin


def _dispatch(engine,wanted,capacity,cohort,wave):
    values,wall,service=engine.run(wanted)
    if [(row['slot'],row['q']) for row in values]!=wanted:
        raise ValueError('Native wave changed ballot order or identity')
    if not all(row['tokens']==len(row['token_ids']) for row in values):
        raise ValueError('Incomplete native ticket token IDs')
    steps=[step for step in getattr(engine,'steps',[]) if step[0]>0]
    seq=[step[0] for step in steps]
    decode_steps=[step[0] for step in steps if step[1]==0]
    prefix_metrics={'count_nonempty_native_steps':len(steps),
         'scheduled_sequences_mean':float(np.mean(seq)) if seq else None,
         'decode_only_sequences_mean':float(np.mean(decode_steps)) if decode_steps else None,
         'average_native_fill_of_configured_max_seqs':float(np.mean(seq)/capacity) if seq else None,
         'scheduled_sequences_p50_p95':np.quantile(seq,[.5,.95]).tolist() if seq else None,
         'scheduled_tokens_total':sum(step[2] for step in steps),'preemptions':sum(step[4] for step in steps)}
    return values,{'cohort':cohort,'wave':wave,'question_count':len({q for _,q in wanted}),
                   'native_scheduler':prefix_metrics,
                   'offers':len(wanted),'engine_wall_s':wall,
                   'scored_wave_wall_s':max(service,wall),
                   'generated_tokens':sum(row['tokens'] for row in values),
                   'logical_prefill_tokens':sum(row['prompt_tokens'] for row in values),
                   # vLLM accepts a queue bigger than max_num_seqs. These are submission
                   # fill, not scheduler-step occupancy or KV/cache observations.
                   'max_num_seqs':capacity,
                   'nominal_ingress_fill':min(len(wanted),capacity)/capacity,
                   'nominal_offers_over_capacity':len(wanted)/capacity}


def _metrics(tickets,questions):
    buckets={q:[] for q in range(questions)}
    for row in tickets:
        buckets[row['q']].append(row)
    votes=[]
    for q,group in buckets.items():
        group.sort(key=lambda r:r['slot'])
        label,correct=winner(group)
        raw=[row|{'answer':row.get('strict_answer',''),'correct':row.get('strict_correct',False)} for row in group]
        strict,strict_correct=winner(raw)
        votes.append({'q':q,'winner':label,'correct':correct,'covered':any(row['correct'] for row in group),
                      'strict_winner':strict,'strict_correct':strict_correct,
                      'strict_covered':any(row['correct'] for row in raw)})
    return votes, {'score_pct':100*float(np.mean([vote['correct'] for vote in votes])),
                  'coverage_pct':100*float(np.mean([vote['covered'] for vote in votes])),
                  'strict_score_pct':100*float(np.mean([vote['strict_correct'] for vote in votes])),
                  'strict_coverage_pct':100*float(np.mean([vote['strict_covered'] for vote in votes]))}


def benchmark_arm(engine,arm,questions,ingress,capacity):
    if arm not in ALL_ARMS or min(questions,ingress,capacity)<1:
        raise ValueError('Invalid service arm configuration')
    tickets=[]
    waves=[]
    retired=[]
    latencies={}
    total=0.
    staged=arm in ('fixed4_plus4','certified_k6')
    end={'base_k4':4,'base_k8':8,'base_k12':12,'fixed4_plus4':8,
         'certified_k6':6,'base_k6_reference':6}[arm]
    start_service=perf_counter()
    for start in range(0,questions,ingress):
        cohort_start=perf_counter()
        cohort=list(range(start,min(start+ingress,questions)))
        rows,phase=_dispatch(engine,assignments(cohort,0,4 if staged else end),capacity,start,1)
        local=phase['scored_wave_wall_s']
        waves.append(phase)
        tickets.extend(rows)
        continue_q=[]
        for q in cohort:
            bank=[row for row in rows if row['q']==q]
            if arm=='certified_k6' and certificate(bank,end):
                retired.append(q)
            elif staged:
                continue_q.append(q)
                continue
            latencies[q]=max(local,perf_counter()-cohort_start)
        if continue_q:
            suffix,phase2=_dispatch(engine,assignments(continue_q,4,end),capacity,start,2)
            local+=phase2['scored_wave_wall_s']
            waves.append(phase2)
            tickets.extend(suffix)
            latencies.update({q:max(local,perf_counter()-cohort_start) for q in continue_q})
        total+=local
    tickets.sort(key=lambda row:(row['q'],row['slot']))
    results,scores=_metrics(tickets,questions)
    total=max(total,perf_counter()-start_service)
    p50,p95=np.quantile(list(latencies.values()),[.5,.95])
    engine_wall=sum(wave['engine_wall_s'] for wave in waves)
    emitted=sum(row['tokens'] for row in tickets)
    return {'arm':arm,**scores,'tickets':tickets,'question_results':results,
            'protocol_slots':end,'retired_after4':retired,'offer_count':len(tickets),
            'generation_waves':len(waves),'wave_rows':waves,'generated_tokens':emitted,
            'logical_prefill_tokens':sum(row['prompt_tokens'] for row in tickets),
            'engine_generation_wall_s':engine_wall,'service_wall_s':total,
            'allocated_gpu_h':total/3600.,'engine_only_gpu_h':engine_wall/3600.,
            'tok_per_engine_second':emitted/engine_wall if engine_wall else None,
            'latency_p50_s':float(p50),'latency_p95_s':float(p95),
            'latency_definition':'Offline admitted cohort at wave-one entry to the scored answer barrier. '
                                 'Certified retired questions leave at first wave barrier. This excludes queue wait outside admission.'}


def audit_exact(engine,live,reference,questions,ingress,capacity):
    missing=[]
    waves=[]
    start_shadow=perf_counter()
    for cohort in range(0,questions,ingress):
        retired=[q for q in live['retired_after4'] if cohort<=q<cohort+ingress]
        if not retired:
            continue
        rows,phase=_dispatch(engine,assignments(retired,4,HORIZON),capacity,cohort,'shadow_omitted')
        missing.extend(rows)
        waves.append(phase)
    shadow=max(sum(wave['scored_wave_wall_s'] for wave in waves),perf_counter()-start_shadow) if waves else 0.
    completed={(row['q'],row['slot']):row for row in (*live['tickets'],*missing)}
    reference_by={(row['q'],row['slot']):row for row in reference['tickets']}
    expected={(q,slot) for q in range(questions) for slot in range(HORIZON)}
    if set(completed)!=expected or set(reference_by)!=expected or len(live['tickets'])+len(missing)!=len(expected):
        raise ValueError('Missing or duplicate ticket in exact audit')
    finished,_=_metrics(completed.values(),questions)
    exact_winner_flips=[q for q,(a,b) in enumerate(zip(live['question_results'],finished)) if a['winner']!=b['winner']]
    ref_different=[q for q,(a,b) in enumerate(zip(live['question_results'],reference['question_results']))
                   if a['winner']!=b['winner']]
    different=[key for key in sorted(expected) if completed[key]['token_ids']!=reference_by[key]['token_ids']
               or completed[key].get('seed')!=reference_by[key].get('seed')]
    return {'status':'PASS' if not exact_winner_flips and not ref_different and not different else 'RUNTIME_MISMATCH',
            'exact_winner_flips':len(exact_winner_flips),'exact_winner_flip_qids':exact_winner_flips,
            'monolithic_winner_flips':len(ref_different),'monolithic_winner_flip_qids':ref_different,
            'monolithic_ticket_token_mismatches':len(different),'monolithic_mismatch_q_slots':different,
            'completed_ticket_count':len(completed),'shadow_offer_count':len(missing),
            'shadow_generated_tokens':sum(row['tokens'] for row in missing),'shadow_fill_wall_s':shadow,
            'shadow_fill_gpu_h':shadow/3600.,'shadow_wave_rows':waves,'shadow_tickets':missing,
            'monolithic_reference_gpu_h':reference['allocated_gpu_h'],
            'guarantee_scope':'Strict chronological-prefix certificate for capped K6. Token identity with standalone '
                              'native batched K6 is separately required for deployed equivalence.'}


def summary_markdown(summary):
    lines=['# MATH L5 dev native vLLM wave benchmark','','| Arm | Score | Coverage | GPU-h | Output tokens | '
           'Offers | p50 / p95 latency (s) |','|---|---:|---:|---:|---:|---:|---:|']
    for name,row in summary['arms'].items():
        lines.append(f'| {name} | {row["score_pct"]:.2f}% | {row["coverage_pct"]:.2f}% | '
                     f'{row["allocated_gpu_h"]:.6f} | {row["generated_tokens"]:,} | {row["offer_count"]:,} | '
                     f'{row["latency_p50_s"]:.3f} / {row["latency_p95_s"]:.3f} |')
    audit=summary['exact_audit']
    lines+=['',f'Exact audit **{audit["status"]}**. Completed-bank winner flips {audit["exact_winner_flips"]}. '
       f'Monolithic K6 winner flips {audit["monolithic_winner_flips"]} and '
       f'token mismatches {audit["monolithic_ticket_token_mismatches"]}. '
       f'Shadow fill {audit["shadow_fill_gpu_h"]:.6f} GPU-h plus separate monolithic reference '
       f'{audit["monolithic_reference_gpu_h"]:.6f} GPU-h. Both excluded from the certified arm.', '',
       'Wave ingress fill is requested sequences divided by configured capacity, clipped at 100%. '
       'Per-wave native_scheduler separately records the observed request-group count each native schedule step, '
       'including decode-only fill. Neither quantity is a GPU occupancy counter. Cohort-barrier latency excludes '
       'external admission delay. Reported winner/coverage use normalized MATH judge.', '']
    return '\n'.join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',required=True,type=Path)
    parser.add_argument('--manifest',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--ingress',type=int,default=64)
    parser.add_argument('--max-num-seqs',type=int,default=512)
    parser.add_argument('--max-num-batched-tokens',type=int,default=8192)
    parser.add_argument('--gpu-memory-utilization',type=float,default=.85)
    parser.add_argument('--max-model-len',type=int,default=4096)
    parser.add_argument('--limit',type=int,default=2048)
    parser.add_argument('--seed',type=int,default=260601)
    parser.add_argument('--temperature',type=float,default=.6)
    parser.add_argument('--top-p',type=float,default=.95)
    args=parser.parse_args()
    data=read_json(args.manifest)
    if set(data)!={'dev','provenance'} or len(data['dev'])!=64 or len({row['source_row_id'] for row in data['dev']})!=64:
        raise ValueError('Expected the frozen dev-only export and 64 distinct questions')
    if any(row['level']!=5 for row in data['dev']):
        raise ValueError('Expected only MATH Level 5 development prompts')
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        settings={key:str(value) if isinstance(value,Path) else value for key,value in vars(args).items()}
        engine_release=importlib.metadata.version('vllm')
        if engine_release!='0.8.5.post1':
            raise ValueError('The native telemetry adapter is pinned to A6000 vLLM 0.8.5.post1')
        contract={'argv_settings':settings,'manifest_sha256':digest(args.manifest),
                  'vllm_native_release':engine_release,'engine_mode':'V0',
                  'visible_cuda_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
                  'model_config_sha256':digest(args.model/'config.json'),
                  'implementation_sha256':{name:digest(Path(__file__).with_name(name)) for name in
                        ('level5_wave_benchmark.py','batched_wave_replay.py','formal_discovery.py','math_pilot_data.py')},
                  'arms':list(ALL_ARMS),'locked_test_opened':False}
        contract_path=args.out/'contract.json'
        if contract_path.exists() and read_json(contract_path)!=contract:
            raise ValueError('Refusing resumed benchmark under another engine or frozen manifest contract')
        atomic_json(contract_path,contract)
        atomic_json(args.out/'progress.json',{'status':'RUNNING','stage':'engine_load','completed_arms':[]})
        engine=Engine(args,data['dev'])
        # Warm-up is isolated from all measured arms and cannot set any policy parameters.
        warmup,_wall,warm_service=engine.run([(0,0)])
        engine_metadata=engine.metadata|{'initialization_wall_s':engine.initialization_wall_s,
                                  'warmup_wall_s':warm_service,'warmup_generated_tokens':warmup[0]['tokens']}
        engine_path=args.out/'engine.json'
        if engine_path.exists():
            previous=read_json(engine_path)
            for field in ('vllm','torch','cuda','gpu','vllm_use_v1','vllm_batch_invariant'):
                if previous[field]!=engine_metadata[field]:
                    raise ValueError('Cannot resume a same-engine benchmark under modified hardware or software')
        else:
            atomic_json(engine_path,engine_metadata)
        n=len(data['dev'])
        measured={}
        for arm in ALL_ARMS:
            atomic_json(args.out/'progress.json',{'status':'RUNNING','stage':arm,'completed_arms':list(measured)})
            output=args.out/'arms'/f'{arm}.json'
            if output.exists():
                measured[arm]=read_json(output)
            else:
                measured[arm]=benchmark_arm(engine,arm,n,args.ingress,args.max_num_seqs)
                atomic_json(output,measured[arm])
        atomic_json(args.out/'progress.json',{'status':'RUNNING','stage':'shadow_fill','completed_arms':list(measured)})
        audit=audit_exact(engine,measured['certified_k6'],measured['base_k6_reference'],n,args.ingress,args.max_num_seqs)
        atomic_json(args.out/'exact_audit.json',audit)
        evidence={'status':'COMPLETE' if audit['status']=='PASS' else audit['status'],
                  'contract_sha256':digest(args.out/'contract.json'),'engine':engine_metadata,
                  'arms':{name:{k:v for k,v in row.items() if k not in ('tickets','question_results')}
                            for name,row in measured.items()},
                  'reference_scope':'base_k6_reference is only for exact audit and excluded from the online policy wall.',
                  'exact_audit':{k:v for k,v in audit.items() if k!='shadow_tickets'},
                  'receipt_sha256':{name:digest(args.out/'arms'/f'{name}.json') for name in measured}}
        atomic_json(args.out/'summary.json',evidence)
        (args.out/'summary.md').write_text(summary_markdown(evidence))
        atomic_json(args.out/'progress.json',{'status':evidence['status'],'stage':'shadow_fill','completed_arms':list(measured)})
        return int(audit['status']!='PASS')*4


if __name__=='__main__':
    raise SystemExit(main())
