#!/usr/bin/env python3
"""Locked MATH L5 native vLLM Base curve and authoritative K20 ballot bank."""

import argparse
import fcntl
import importlib.metadata
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from contrastive_spectral import grouped_vote
from formal_discovery import atomic_json, digest, read_json
from level5_wave_benchmark import Engine, _dispatch, _metrics, assignments, request_seed


K_VALUES=(1,4,8,12,20)
VLLM='0.8.5.post1'
UUID='GPU-dc3a1e64-31d9-7119-f292-487343d1fa33'
MODEL_CONFIG_SHA256='7463bb0ea78315365e6c6b74de4e73bbcc8359dfb0c5a737584e077d42c0b03c'
SETTINGS={'temperature':.6,'top_p':.95,'limit':2048,'ingress':64,'max_num_seqs':128,
          'max_num_batched_tokens':8192,'max_model_len':4096,'gpu_memory_utilization':.80,'seed':260601}
N=256


def verify_frozen_paths(path, expected_sha256, manifest):
    if digest(path)!=expected_sha256:
        raise ValueError('Signed freeze checksum mismatch')
    protocol=read_json(path)
    if digest(manifest)!=protocol['locked_manifest_sha256']:
        raise ValueError('Signed locked manifest checksum mismatch')
    if 'track1' not in protocol['contracts'] or not isinstance(protocol['artifact_sha256'],dict):
        raise ValueError('Signed freeze does not authorize Track 1')
    engine=protocol['contracts']['track1']
    expected=SETTINGS.copy()
    for old,new in (('limit','max_new_tokens'),('ingress','cohort_questions'),('seed','seed_base')):
        expected[new]=expected.pop(old)
    expected|={'host':'BKS','physical_gpu_uuid':UUID,'runtime':f'vLLM {VLLM} V0','k':list(K_VALUES)}
    if any(engine.get(name)!=value for name,value in expected.items()):
        raise ValueError('Track 1 engine settings do not match the signed protocol')
    locked_judge=digest(Path(__file__).with_name('math_pilot_data.py'))
    if protocol['artifact_sha256'].get('math_pilot_data.py')!=locked_judge:
        raise ValueError('Normalized judge implementation differs from the signed protocol')
    return protocol


def locked_questions(manifest):
    export=read_json(manifest)
    if set(export)!={'test','provenance'}:
        raise ValueError('Expected test-only locked export')
    questions=export['test']
    if len(questions)!=N or len({row['source_row_id'] for row in questions})!=N or any(row['level']!=5 for row in questions):
        raise ValueError('Expected exactly 256 frozen unique MATH Level 5 questions')
    return questions


def require_bks_gpu1():
    import torch

    if (os.environ.get('CUDA_VISIBLE_DEVICES')!='1' or os.environ.get('THRIFT_LOCKED_GPU_UUID')!=UUID
            or torch.cuda.device_count()!=1 or f'GPU-{torch.cuda.get_device_properties(0).uuid}'!=UUID):
        raise ValueError('Expected the leased physical BKS GPU1 with native vLLM numeric masking')


def ballot_grid(tickets,n,k):
    bank=[[None]*k for _ in range(n)]
    for row in tickets:
        q,slot=row['q'],row['slot']
        if not 0<=q<n or not 0<=slot<k or bank[q][slot] is not None:
            raise ValueError('Out-of-plan or duplicate ticket')
        if row['tokens']!=len(row['token_ids']):
            raise ValueError('Native ballot omitted token IDs')
        bank[q][slot]=row
    if any(row is None for group in bank for row in group):
        raise ValueError('Native ballot bank is incomplete')
    return bank


class AuthoritativeEngine(Engine):
    def __init__(self,args,questions,*,use_pinned_token_prompts=False):
        super().__init__(args,questions)
        tokenizer=self.engine.get_tokenizer()
        self.prompt_ids=[list(tokenizer.encode(prompt,add_special_tokens=False)) for prompt in self.prompts]
        expected=dict(zip(self.prompts,self.prompt_ids))
        native=self.engine.generate

        def checked_native(prompts,*args,**kwargs):
            payload=[{'prompt_token_ids':expected[prompt]} for prompt in prompts] if use_pinned_token_prompts else prompts
            outputs=native(payload,*args,**kwargs)
            for prompt,out in zip(prompts,outputs):
                if out.prompt_token_ids is None or list(out.prompt_token_ids)!=expected[prompt]:
                    raise ValueError('Native prefill tokens differ from the replay token contract')
            return outputs

        self.engine.generate=checked_native


def freeze_record(path,value):
    if path.exists() and read_json(path)!=value:
        raise ValueError(f'Frozen run artifact changed: {path.name}')
    if not path.exists():
        atomic_json(path,value)


def generation_arm(engine,output,k,question_ids):
    path=output/'arms'/f'k{k}'
    receipt_hash={}
    tickets=[]
    cohort_times=[]
    waves=[]
    atomic_json(output/'progress.json',{'status':'RUNNING','stage':f'base_k{k}','cohorts_done':0})
    for begin in range(0,len(question_ids),SETTINGS['ingress']):
        expected=assignments(range(begin,min(begin+SETTINGS['ingress'],len(question_ids))),0,k)
        cohort=path/'receipts'/f'{begin:04}.json'
        if not cohort.exists():
            start=perf_counter()
            rows,wave=_dispatch(engine,expected,SETTINGS['max_num_seqs'],begin,1)
            receipt={'tickets':rows,'wave':wave,'cohort_service_wall_s':perf_counter()-start}
            atomic_json(cohort,receipt)
        record=read_json(cohort)
        if [(row['slot'],row['q']) for row in record['tickets']]!=expected or any(
            row['seed']!=request_seed(SETTINGS['seed'],row['q'],row['slot']) for row in record['tickets']):
            raise ValueError('Native receipt changed request order or per-ticket seed')
        tickets.extend(record['tickets'])
        cohort_times.append(record['cohort_service_wall_s'])
        waves.append(record['wave'])
        receipt_hash[cohort.name]=digest(cohort)
        atomic_json(output/'progress.json',{'status':'RUNNING','stage':f'base_k{k}','cohorts_done':len(waves),
                                          'generated_tickets':len(tickets)})
    ballot_grid(tickets,len(question_ids),k)
    vote_file=path/'winners.json'
    summary_file=path/'summary.json'
    if summary_file.exists():
        previous=read_json(summary_file)
        if previous['receipt_sha256']!=receipt_hash or previous['winners_sha256']!=digest(vote_file):
            raise ValueError('Completed Base arm receipts changed')
        return previous
    now=perf_counter()
    votes,scores=_metrics(tickets,len(question_ids))
    vote_wall=perf_counter()-now
    atomic_json(vote_file,{'question_ids':question_ids,'winners':votes})
    device_wall=sum(cohort_times)+vote_wall
    engine_wall=sum(wave['engine_wall_s'] for wave in waves)
    tokens=sum(wave['generated_tokens'] for wave in waves)
    native_latencies=[row['native_request_wall_s'] for row in tickets if row['native_request_wall_s'] is not None]
    latency=[wall for wall,k_wave in zip(cohort_times,waves) for _ in range(k_wave['question_count'])]
    result={'status':'COMPLETE','k':k,**scores,'aggregation_loss_pp':scores['coverage_pct']-scores['score_pct'],
            'generated_tokens':tokens,'logical_prefill_tokens':sum(row['prompt_tokens'] for row in tickets),
            'calls':len(tickets),'vllm_generation_wall_s':engine_wall,'score_vote_wall_s':vote_wall,
            'cohort_scored_wall_s':sum(cohort_times),'generation_only_gpu_h':engine_wall/3600.,
            'measured_gpu_resident_h':device_wall/3600.,'latency_p50_p95_s':np.quantile(latency,[.5,.95]).tolist(),
            'native_request_p50_p95_s':np.quantile(native_latencies,[.5,.95]).tolist() if native_latencies else None,
            'latency_scope':'Cohort submission through generated ballots and per-ballot grading, excluding external queue and receipt IO',
            'generated_token_per_engine_second':tokens/engine_wall,'waves':waves,'receipt_sha256':receipt_hash,
            'winners_sha256':digest(vote_file),'model_load_and_warmup_in_arm_cost':False}
    atomic_json(summary_file,result)
    return result


def verified_arm_bank(run,k):
    path=run/'arms'/f'k{k}'
    root=read_json(run/'summary.json')
    if root['contract_sha256']!=digest(run/'contract.json') or root['arm_summary_sha256'][str(k)]!=digest(path/'summary.json'):
        raise ValueError('Base arm summary disagrees with immutable completion record')
    summary=read_json(path/'summary.json')
    tickets=[]
    for name,checksum in summary['receipt_sha256'].items():
        receipt=path/'receipts'/name
        if digest(receipt)!=checksum:
            raise ValueError(f'Native ballot receipt changed: {name}')
        tickets.extend(read_json(receipt)['tickets'])
    return ballot_grid(tickets,N,k)


def replay_bank(bank,score_rows,cal,k_values=K_VALUES):
    # The signed protocol gives a missing pre-answer score the neutral mass.
    scores=np.zeros((len(bank[0]),len(bank)),dtype=float)
    seen=set()
    for q,slot,certainty in score_rows:
        if (q,slot) in seen:
            raise ValueError('Duplicate certainty receipt')
        seen.add((q,slot))
        if certainty is not None:
            scores[slot,q]=(certainty-cal['support_mean'])/cal['support_std']
    if len(seen)!=scores.size:
        raise ValueError('Missing certainty receipt')
    result={}
    answers=np.asarray([[row['answer'] for row in group] for group in bank],dtype=object).T
    flags=np.asarray([[row['correct'] for row in group] for group in bank],dtype=bool).T
    lengths=np.asarray([[row['tokens'] for row in group] for group in bank],dtype=np.int64).T
    for k in k_values:
        record={'measured_online_gpu_h':None,'scope':'chronological prefix of the identical native K20 archive'}
        for title,beta in (('normalized_uniform',0.),('normalized_certainty',cal['beta'])):
            vote=grouped_vote(answers[:k],flags[:k],scores[:k],beta=beta,cap=2.,scale=1000)
            if vote['flips']:
                raise ArithmeticError('Fixed archived-bank exact vote changed the plurality winner')
            majority=vote['wins']
            coverage=vote['coverage']
            record[title]={'score_pct':100*float(majority.mean()),'coverage_pct':100*float(coverage.mean()),
                           'aggregation_loss_pp':100*float((coverage&~majority).mean()),
                           'winner':vote['winner'].tolist(),'winner_correct':majority.tolist(),
                           'certified_prefix_calls':vote['calls'].tolist(),'mean_certified_calls':float(vote['calls'].mean()),
                           'cap_unseen_mass':vote['max_weight'],'exact_flips':vote['flips'],
                           'bank_tokens':int(lengths[:k].sum()),
                           'replay_tokens':int(lengths[:k][np.arange(k)[:,None]<vote['calls']].sum())}
        result[f'k{k}']=record
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('model','manifest','out','freeze'):
        parser.add_argument(f'--{key}',required=True,type=Path)
    parser.add_argument('--expected-freeze-sha256',required=True)
    args=parser.parse_args()
    verify_frozen_paths(args.freeze,args.expected_freeze_sha256,args.manifest)
    if digest(args.model/'config.json')!=MODEL_CONFIG_SHA256 or importlib.metadata.version('vllm')!=VLLM:
        raise ValueError('Expected frozen Qwen config and verified official BKS native vLLM release')
    require_bks_gpu1()
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/'run.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (args.out/'summary.json').exists():
            return
        data=locked_questions(args.manifest)
        ids=[row['source_row_id'] for row in data]
        options=vars(args)|SETTINGS
        contract={'freeze_sha256':args.expected_freeze_sha256,'manifest_sha256':digest(args.manifest),
                  'model_config_sha256':MODEL_CONFIG_SHA256,'vllm_version':VLLM,'engine_mode':'V0','physical_gpu_uuid':UUID,
                  'settings':SETTINGS,'k_values':list(K_VALUES),'question_ids':ids,
                  'sources':{name:digest(Path(__file__).with_name(name)) for name in
                      ('level5_locked_native.py','level5_wave_benchmark.py','math_pilot_data.py')}}
        freeze_record(args.out/'contract.json',contract)
        atomic_json(args.out/'progress.json',{'status':'RUNNING','stage':'native_engine_load'})
        engine=AuthoritativeEngine(argparse.Namespace(**options),data)
        freeze_record(args.out/'engine.json',engine.metadata)
        freeze_record(args.out/'native_prompt_ids.json',{'question_ids':ids,'prompt_ids':engine.prompt_ids})
        # Warm up once outside arm timing, using the pinned engine and a frozen prompt.
        _,_,warm=engine.run([(20,0)])
        atomic_json(args.out/'setup_cost.json',{'initialization_wall_s':engine.initialization_wall_s,
                                                'warmup_wall_s':warm,'gpu_uuid':UUID})
        arms={str(k):generation_arm(engine,args.out,k,ids) for k in K_VALUES}
        atomic_json(args.out/'summary.json',{'status':'COMPLETE','arms':arms,
            'contract_sha256':digest(args.out/'contract.json'),'native_prompt_ids_sha256':digest(args.out/'native_prompt_ids.json'),
            'engine_sha256':digest(args.out/'engine.json'),'arm_summary_sha256':{str(k):digest(args.out/'arms'/f'k{k}'/'summary.json')
            for k in K_VALUES},'authoritative_readout_bank':'K20','locked_test_opened':True})
        atomic_json(args.out/'progress.json',{'status':'COMPLETE','stage':'native_generation'})


if __name__=='__main__':
    main()
