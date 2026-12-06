#!/usr/bin/env python3
"""Same-panel Llama family replication with pre-test support-only certainty calibration."""

import argparse
import fcntl
import importlib.metadata
from pathlib import Path
from time import perf_counter

import numpy as np

from formal_discovery import atomic_json, digest, read_json
from level5_locked_native import (AuthoritativeEngine, SETTINGS, UUID, VLLM, ballot_grid, freeze_record,
                                  generation_arm, locked_questions, request_seed, require_bks_gpu1, verified_arm_bank)
from level5_locked_readout import run_certainty, score_exact_ids

K=(1,4,8,20)
SUPPORT_N=120
SUPPORT_DRAWS=2
SUPPORT_SEED=791173
MODEL=Path('/data1/dhz/Model/Meta-Llama-3.1-8B-Instruct')
MODEL_HASHES={
    'config.json':'29e4c210b0d6ac178b16b2a255a568bdb23b581e50ca1ef6a6d071dd85704e6e',
    'tokenizer.json':'79e3e522635f3171300913bb421464a87de6222182a0570b9b2ccba2a964b2b4',
    'tokenizer_config.json':'177c7b61e616fecb84c17ce0591acb92c6c4d60e9ac5ababfb940ff23bbcd424',
    'generation_config.json':'189fb0c0d7fd8a527db217c0a60a0e013f0394cd8800f9697a666a9e75e5f7fd',
    'model.safetensors.index.json':'146776fce3f6db1103aa6f249e65ee5544c5923ce6f971b092eee79aa6e5d37b',
}


def support_prompts(path,expected):
    if digest(path)!=expected:
        raise ValueError('Support prompts checksum differs from the replication protocol')
    value=read_json(path)
    if set(value)!={'support'} or any(set(q)!={'source_row_id','level','messages'} for q in value['support']):
        raise ValueError('Support calibration export must contain no labels or answer fields')
    rows=value['support']
    if len(rows)!=SUPPORT_N or len({row['source_row_id'] for row in rows})!=SUPPORT_N or any(row['level']!=5 for row in rows):
        raise ValueError('Expected the frozen 120 unique support prompts')
    return rows


def support_calibration(scores,expected):
    values=np.asarray(scores,dtype=float)
    finite=values[np.isfinite(values)]
    if len(values)!=expected or len(finite)<2 or finite.std()<=0:
        raise ValueError('Expected a complete support score ledger and nonzero finite spread')
    return {'count':expected,'finite':len(finite),'support_mean':float(finite.mean()),
            'support_std':float(finite.std()),'beta':.25,'score_clip':2.,'scale':1000,'missing':'neutral'}


def static_protocol(args):
    if digest(args.freeze)!=args.expected_freeze_sha256:
        raise ValueError('Separate Llama freeze checksum mismatch')
    plan=read_json(args.freeze)
    if (plan['locked_manifest_sha256']!=digest(args.manifest) or plan['parent_protocol_sha256']!=digest(args.parent_freeze)
            or read_json(args.parent_freeze)['locked_manifest_sha256']!=plan['locked_manifest_sha256']
            or plan['settings']!=SETTINGS or plan['k_values']!=list(K) or plan['vllm']!=VLLM
            or plan['support_generation']!={'count':SUPPORT_N,'draws':SUPPORT_DRAWS,'seed':SUPPORT_SEED}
            or plan['weighting']!={'beta':.25,'score_clip':2.,'scale':1000,'missing':'neutral'}
            or plan['model_hashes']!=MODEL_HASHES or Path(plan['model_path'])!=MODEL or args.model!=MODEL):
        raise ValueError('Replication inputs do not match the separately pinned protocol')
    release=Path(__file__).parent
    expected=('llama_locked_replication.py','level5_locked_native.py','level5_locked_readout.py','math_pilot_data.py')
    if any(digest(release/key)!=plan['implementation_sha256'][key] for key in expected):
        raise ValueError('Llama replication implementation changed after its independent freeze')
    for key,checksum in MODEL_HASHES.items():
        if digest(args.model/key)!=checksum:
            raise ValueError(f'Llama model artifact changed: {key}')
    manifest=read_json(args.model/'model.safetensors.index.json')['weight_map']
    names=sorted(set(manifest.values()))
    if len(names)!=4 or any(not (args.model/key).is_file() for key in names):
        raise ValueError('Cannot resolve all four pinned Llama safetensors shards')
    sizes={key:(args.model/key).stat().st_size for key in names}
    if sizes!=plan['checkpoint_shard_bytes']:
        raise ValueError('Llama safetensors shard sizes changed')
    return plan


def generate_support(args,plan,support):
    out=args.out/'support_native'
    out.mkdir(parents=True,exist_ok=True)
    freeze_record(out/'contract.json',{'freeze_sha256':args.expected_freeze_sha256,'support_only':True,
        'support_sha256':digest(args.support),'physical_gpu_uuid':UUID})
    if (out/'summary.json').exists():
        return
    engine=AuthoritativeEngine(argparse.Namespace(**(vars(args)|SETTINGS)),support,use_pinned_token_prompts=True)
    freeze_record(out/'prompt_ids.json',{'question_ids':[q['source_row_id'] for q in support],'prompt_ids':engine.prompt_ids})
    freeze_record(out/'engine.json',engine.metadata)
    receipts={}
    costs=0.
    for start in range(0,len(support),SETTINGS['ingress']):
        path=out/'receipts'/f'{start:04}.json'
        wanted=[(slot,q) for q in range(start,min(start+SETTINGS['ingress'],len(support))) for slot in range(SUPPORT_DRAWS)]
        if not path.exists():
            prompts=[engine.prompts[q] for _,q in wanted]
            params=[engine.params(n=1,temperature=SETTINGS['temperature'],top_p=SETTINGS['top_p'],max_tokens=SETTINGS['limit'],
                                  seed=request_seed(SUPPORT_SEED,q,slot)) for slot,q in wanted]
            begin=perf_counter()
            values=engine.engine.generate(prompts,params,use_tqdm=False)
            if len(values)!=len(wanted) or any(len(row.outputs)!=1 for row in values):
                raise ValueError('Native support scorer changed request cardinality')
            rows=[]
            for (slot,q),value in zip(wanted,values):
                completion=value.outputs[0]
                rows.append({'q':q,'slot':slot,'text':completion.text,'token_ids':list(completion.token_ids),
                             'tokens':len(completion.token_ids)})
            atomic_json(path,{'generation_wall_s':perf_counter()-begin,'rows':rows})
        saved=read_json(path)
        if [(r['slot'],r['q']) for r in saved['rows']]!=wanted:
            raise ValueError('Support receipt order differs from frozen seed plan')
        costs+=saved['generation_wall_s']
        receipts[path.name]=digest(path)
    atomic_json(out/'summary.json',{'status':'COMPLETE','receipt_sha256':receipts,'prompt_ids_sha256':digest(out/'prompt_ids.json'),
                                    'generation_gpu_h':costs/3600.,'load_wall_s':engine.initialization_wall_s})


def calibrate(args,plan,support):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path=args.out/'support_calibration.json'
    if path.exists():
        load_calibration(path,plan,args.expected_freeze_sha256)
        return
    source=args.out/'support_native'
    summary=read_json(source/'summary.json')
    if (read_json(source/'contract.json')['freeze_sha256']!=args.expected_freeze_sha256
            or digest(source/'prompt_ids.json')!=summary['prompt_ids_sha256']):
        raise ValueError('Support tokens do not belong to this replication freeze')
    prompts=read_json(source/'prompt_ids.json')
    if prompts['question_ids']!=[row['source_row_id'] for row in support]:
        raise ValueError('Support native prompt ID ledger differs from the approved support panel')
    rows=[]
    for name,checksum in summary['receipt_sha256'].items():
        receipt=source/'receipts'/name
        if digest(receipt)!=checksum:
            raise ValueError('Support native ticket receipt changed')
        rows.extend(read_json(receipt)['rows'])
    ballot_grid(rows,SUPPORT_N,SUPPORT_DRAWS)
    start=perf_counter()
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,device_map={'':'cuda'},
                                               attn_implementation='sdpa',local_files_only=True).eval()
    load_wall=perf_counter()-start
    rows.sort(key=lambda row:row['tokens'])
    features=[]
    start=perf_counter()
    for i in range(0,len(rows),4):
        features.extend(score_exact_ids(prompts['prompt_ids'],rows[i:i+4],model,tokenizer,torch))
    elapsed=perf_counter()-start
    atomic_json(args.out/'support_certainty_receipts.json',{'rows':features,'support_bank_sha256':digest(source/'summary.json')})
    record=support_calibration([r['pre_boxed_self_certainty'] for r in features],SUPPORT_N*SUPPORT_DRAWS)
    freeze_record(path,record|{'freeze_sha256':args.expected_freeze_sha256,'support_manifest_sha256':digest(args.support),
        'checkpoint_config_sha256':MODEL_HASHES['config.json'],'readout_receipts_sha256':digest(args.out/'support_certainty_receipts.json'),
        'labels_used':False,'support_only':True,'cold_load_wall_s':load_wall,'reader_wall_s':elapsed,
        'support_generation_gpu_h':summary['generation_gpu_h']})


def load_calibration(path,plan,freeze_hash):
    v=read_json(path)
    if (v['freeze_sha256']!=freeze_hash or v['support_manifest_sha256']!=plan['support_manifest_sha256']
            or not v['support_only'] or v['labels_used'] or v['checkpoint_config_sha256']!=MODEL_HASHES['config.json']
            or v['count']!=SUPPORT_N*SUPPORT_DRAWS or not 1<v['finite']<=v['count']
            or not np.isfinite([v['support_mean'],v['support_std']]).all() or v['support_std']<=0
            or any(v[key]!=val for key,val in plan['weighting'].items())
            or digest(path.parent/'support_certainty_receipts.json')!=v['readout_receipts_sha256']):
        raise ValueError('Expected the separately frozen, Llama-only, unlabeled support calibration')
    return v


def generate_test(args,questions,native):
    if (native/'summary.json').exists():
        return
    ids=[row['source_row_id'] for row in questions]
    contract={'freeze_sha256':args.expected_freeze_sha256,'manifest_sha256':digest(args.manifest),
              'physical_gpu_uuid':UUID,'settings':SETTINGS,'k_values':list(K),'calibration_sha256':digest(args.calibration),
              'model_artifacts':MODEL_HASHES,'source_sha256':digest(Path(__file__))}
    freeze_record(native/'contract.json',contract)
    engine=AuthoritativeEngine(argparse.Namespace(**(vars(args)|SETTINGS)),questions,use_pinned_token_prompts=True)
    freeze_record(native/'engine.json',engine.metadata)
    freeze_record(native/'native_prompt_ids.json',{'question_ids':ids,'prompt_ids':engine.prompt_ids})
    _,_,warm=engine.run([(20,0)])
    atomic_json(native/'setup_cost.json',{'initialization_wall_s':engine.initialization_wall_s,'warmup_wall_s':warm})
    arms={str(k):generation_arm(engine,native,k,ids) for k in K}
    atomic_json(native/'summary.json',{'status':'COMPLETE','arms':arms,'contract_sha256':digest(native/'contract.json'),
        'native_prompt_ids_sha256':digest(native/'native_prompt_ids.json'),
        'arm_summary_sha256':{str(k):digest(native/'arms'/f'k{k}'/'summary.json') for k in K},'authoritative_readout_bank':'K20'})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('preflight','support-native','support-readout','native','readout'))
    for key in ('model','manifest','support','out','freeze','parent-freeze'):
        parser.add_argument(f'--{key}',required=True,type=Path)
    parser.add_argument('--expected-freeze-sha256',required=True)
    args=parser.parse_args()
    plan=static_protocol(args)
    support=support_prompts(args.support,plan['support_manifest_sha256'])
    if args.phase=='preflight':
        print('LLAMA_REPLICATION_CPU_PREFLIGHT_OK')
        return
    require_bks_gpu1()
    if importlib.metadata.version('vllm')!=VLLM:
        raise ValueError('Expected the same official vLLM V0 family baseline runtime')
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/'phase.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.phase=='support-native':
            generate_support(args,plan,support)
        elif args.phase=='support-readout':
            calibrate(args,plan,support)
        else:
            args.calibration=args.out/'support_calibration.json'
            load_calibration(args.calibration,plan,args.expected_freeze_sha256)
            questions=locked_questions(args.manifest)
            if {q['source_row_id'] for q in support}&{q['source_row_id'] for q in questions}:
                raise ValueError('Support and locked question IDs overlap')
            args.native=args.out/'native'
            if args.phase=='native':
                generate_test(args,questions,args.native)
            else:
                args.out=args.out/'readout'
                root=read_json(args.native/'summary.json')
                run_certainty(args,plan,root,verified_arm_bank(args.native,20),questions,
                              calibration_loader=load_calibration,k_values=K)


if __name__=='__main__':
    main()
