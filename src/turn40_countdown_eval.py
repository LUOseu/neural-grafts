#!/usr/bin/env python3
"""Stock vLLM V0 evaluation of the fixed Countdown dev64 GRPO comparison."""

import argparse
from collections import defaultdict
from contextlib import nullcontext
from importlib.metadata import version
from math import ceil
import os
from pathlib import Path
import re
import subprocess
from time import perf_counter
from types import SimpleNamespace

from formal_discovery import atomic_json, digest, read_json
from turn38_countdown import MAX_NEW, MODEL_SHA, TOKENIZER_SHA, score_bank
from turn39_countdown import DEV_SHA
from turn39_countdown_eval import DECODE_SEED, MODES, SLOTS, answer_onset, certainty_comparison
from turn40_countdown_data import judges


TARGET_MODULES = {'q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'}
DEPTH = {'last2': [26, 27], 'last4': [24, 25, 26, 27], 'full': []}
ORIGINAL_VOCAB = 152064


def validate_adapter_config(config, arm):
    if (config.get('peft_type') != 'LORA' or config.get('r') != 16
            or set(config.get('target_modules') or []) != TARGET_MODULES):
        raise ValueError('The stock PEFT checkpoint must be rank 16 over all seven projections')
    if sorted(config.get('layers_to_transform') or []) != DEPTH[arm]:
        raise ValueError(f'The stock PEFT checkpoint depth is not the declared {arm} architecture')


def ballot_metrics(ballots):
    out = score_bank(ballots)
    representative = next((r for r in ballots if r['answer'] and r['answer'] == out['winner']), None)
    metrics = out | {'official_plurality_representative_correct': bool(representative and representative['official_correct']),
                     'truncated_tickets':sum(r['finish_reason'] == 'length' for r in ballots)}
    if all('preanswer_certainty' in row for row in ballots):
        metrics.update(certainty_comparison(ballots))
    return metrics


def guard_gpu(uuid):
    import torch

    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not re.fullmatch('[0-9]+', visible) or torch.cuda.device_count() != 1:
        raise ValueError('The native evaluator requires one exclusive numeric physical GPU index')
    seen, used = subprocess.check_output(['nvidia-smi','-i',visible,
        '--query-gpu=uuid,memory.used','--format=csv,noheader,nounits'],text=True).strip().split(',')
    runtime = str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')
    if seen.strip() != uuid or f'GPU-{runtime}' != uuid or int(used.strip()) >= 500:
        raise ValueError('One-card evaluation GPU identity or idle state changed')


def adapter_audit(path, arm):
    from safetensors import safe_open

    config = path / 'adapter_config.json'
    weights = path / 'adapter_model.safetensors'
    validate_adapter_config(read_json(config),arm)
    layers = DEPTH[arm] or range(28)
    expected = {(layer, proj, kind) for layer in layers for proj in TARGET_MODULES for kind in ('A','B')}
    actual = set()
    with safe_open(weights,framework='pt',device='cpu') as tensors:
        for name in tensors.keys():
            parsed = re.fullmatch(r'base_model\.model\.model\.layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)'
                                  r'\.lora_([AB])(?:\.default)?\.weight',name)
            if not parsed:
                raise ValueError(f'Trained PEFT tensors contain an unexpected module: {name}')
            layer, target, kind = parsed.groups()
            shape = tensors.get_slice(name).get_shape()
            rank_axis = 0 if kind == 'A' else 1
            if len(shape) != 2 or shape[rank_axis] != 16:
                raise ValueError('An exported PEFT factor shape does not match rank 16')
            actual.add((int(layer),target,kind))
    if actual != expected:
        raise ValueError('Actual adapter tensors differ from the declared PEFT depth and all-seven scope')
    return {'config_sha256': digest(config), 'weights_sha256': digest(weights),
            'lora_tensors': len(actual), 'layers': list(layers), 'projections': sorted(TARGET_MODULES)}


def evaluate(args):
    os.environ['VLLM_USE_V1'] = '0'
    import torch
    from vllm import LLM, SamplingParams
    from native_online_certainty import NativeCertainty
    from native_online_certainty_kernel import read_full_vocabulary
    from turn40_checkpoint_merge import native_checkpoint_overlay

    guard_gpu(args.gpu_uuid)
    if (digest(args.dev) != DEV_SHA or digest(args.model / 'config.json') != MODEL_SHA
            or digest(args.model / 'tokenizer.json') != TOKENIZER_SHA or version('vllm') != '0.8.5.post1'):
        raise ValueError('Expected the frozen model, isolated dev64 and stock native vLLM version')
    if (args.arm == 'base' and (args.adapter or args.merged)) or (args.arm != 'base' and not (args.adapter and args.merged)):
        raise ValueError('Every fitted arm requires the official source adapter and its sealed physical merge')
    adapter = adapter_audit(args.adapter,args.arm) if args.adapter else None
    overlay = None
    if args.merged:
        manifest = args.merged / 'overlay_manifest.json'
        proof = read_json(manifest)
        if (proof['status'] != 'COMPLETE' or proof['inputs']['adapter_tensor_sha256'] != adapter['weights_sha256']
                or proof['inputs']['adapter_config_sha256'] != adapter['config_sha256']
                or set(proof['inputs']['layers']) != set(adapter['layers'])
                or len(proof['targets']) != len(adapter['layers']) * len(TARGET_MODULES)):
            raise ValueError('Merged BF16 checkpoint is detached from the exact official PEFT adapter')
        overlay = {'manifest_sha256':digest(manifest),'derived_weight_sha256':proof['derived_sha256'],
                   'merged_parameters':len(proof['targets'])}
    dev = read_json(args.dev)['dev']
    messages, grade, _ = judges()
    args.out.mkdir(parents=True,exist_ok=True)
    contract_path = args.out / 'contract.json'
    start = perf_counter()
    with native_checkpoint_overlay(args.merged) if args.merged else nullcontext():
        engine = LLM(model=str(args.merged or args.model),dtype='bfloat16',tensor_parallel_size=1,max_model_len=2048,
                     gpu_memory_utilization=.90,max_num_seqs=SLOTS,max_num_batched_tokens=8192,
                     enable_chunked_prefill=True,enable_prefix_caching=True,num_scheduler_steps=1,
                     disable_log_stats=True,trust_remote_code=False,enable_lora=False)
    tokenizer = engine.get_tokenizer()
    prompts = [{'prompt_token_ids':tokenizer.apply_chat_template(messages(row),tokenize=True,add_generation_prompt=True)}
               for row in dev]
    scheduler = engine.llm_engine.scheduler[0]
    cfg = engine.llm_engine.cache_config
    worst = max(len(p['prompt_token_ids']) for p in prompts)
    slots = min(SLOTS,int(cfg.num_gpu_blocks*.97)//ceil((worst+MAX_NEW+2)/cfg.block_size))
    if slots!=SLOTS:
        raise ValueError('Cannot guarantee the predeclared conservative common 64-sequence cap')
    scheduler.scheduler_config.max_num_seqs = slots
    engine.generate([{'prompt_token_ids':[40,50,60]}], SamplingParams(temperature=0,max_tokens=8),use_tqdm=False)
    engine_setup_s = perf_counter()-start
    certainty = NativeCertainty(SimpleNamespace(engine=engine),torch,read_full_vocabulary)

    def run_slab(slab,temp,observe,reference_steps=0,cap=MAX_NEW):
        params = [SamplingParams(n=1,temperature=temp,top_p=.95 if temp else 1.,
                                max_tokens=cap,seed=seed) for _,_,seed in slab]
        before = scheduler.num_cumulative_preemption
        start = perf_counter()
        with certainty.record(reference_steps) if observe else nullcontext():
            replies = engine.generate([prompts[q] for q,_,_ in slab],params,use_tqdm=False)
        generation_s = perf_counter()-start
        if scheduler.num_cumulative_preemption!=before or len(replies)!=len(slab):
            raise ValueError('No-preemption native contract violated for a frozen request slab')
        rows = []
        for (q,slot,seed),result in zip(slab,replies):
            if list(result.prompt_token_ids)!=prompts[q]['prompt_token_ids'] or len(result.outputs)!=1:
                raise ValueError('Stock native result changed a request identity')
            one, = result.outputs
            token_ids = list(one.token_ids)
            rows.append({'q':q,'slot':slot,'seed':seed,'source_row_id':dev[q]['source_row_id'],
                         'text':one.text,'token_ids':token_ids,'tokens':len(token_ids),'finish_reason':one.finish_reason})
        proof = certainty.reconstruct(rows) if observe else None
        if proof is not None:
            if proof['vocab_size']!=ORIGINAL_VOCAB or proof['captured_decode_tokens']!=sum(r['tokens'] for r in rows):
                raise ValueError('Same-pass telemetry changed vocabulary or missed committed native decode tokens')
            for row in rows:
                trace = row.pop('certainty_trace_fp32')
                point = answer_onset(tokenizer,row['token_ids'],row['text'])
                row['preanswer_tokens'] = point or 0
                row['preanswer_certainty'] = sum(trace[:point])/point if point else None
        return rows,generation_s,perf_counter()-start,proof

    sentinel_ids = [(q,0,DECODE_SEED+q) for q in range(8)]
    if engine.reset_prefix_cache() is not True:
        raise ValueError('Cannot isolate the original-vocabulary observer warm-up')
    _,_,observer_warmup_s,reference = run_slab(sentinel_ids,.3,True,reference_steps=4,cap=8)
    if engine.reset_prefix_cache() is not True:
        raise ValueError('Cannot isolate plain native timings before certainty capture')
    plain,plain_gen,plain_wall,_ = run_slab(sentinel_ids,.3,False)
    if engine.reset_prefix_cache() is not True:
        raise ValueError('Cannot isolate observed native timings from prior cache state')
    measured,observed_gen,observed_wall,observed_proof = run_slab(sentinel_ids,.3,True)
    sentinel = {'tickets':len(sentinel_ids),'same_token_ids':sum(a['token_ids']==b['token_ids'] for a,b in zip(plain,measured)),
                'plain_generation_s':plain_gen,'observed_generation_s':observed_gen,'plain_service_s':plain_wall,
                'observed_service_s':observed_wall,'plain_tokens':sum(r['tokens'] for r in plain),
                'observed_tokens':sum(r['tokens'] for r in measured),'fp32_reference':reference,
                'observed_committed_tokens':observed_proof['captured_decode_tokens'],
                'observer_warmup_and_fp32_reference_wall_s':observer_warmup_s}
    contract = {'arm':args.arm,'dev_sha256':DEV_SHA,'model_sha256':MODEL_SHA,'tokenizer_sha256':TOKENIZER_SHA,
                'gpu_uuid':args.gpu_uuid,'vllm':'0.8.5.post1','engine':'V0','effective_max_sequences':slots,
                'cap':MAX_NEW,'seed':DECODE_SEED,'test_used':False,'adapter':adapter,'physical_bf16_overlay':overlay,
                'telemetry':'same-pass original-vocab KL(U||p), mean strictly before final complete answer tag',
                'certainty_sentinel':sentinel,'scheduler_gpu_blocks':cfg.num_gpu_blocks,'gpu_setup_wall_s':engine_setup_s,
                'native_config':{'gpu_memory_utilization':.90,'max_num_batched_tokens':8192,'prefill_chunking':True,
                                 'prefix_caching':True,'enable_lora':False}}
    if contract_path.exists():
        previous = read_json(contract_path)
        actual = ['gpu_uuid','arm','adapter','physical_bf16_overlay','dev_sha256','vllm','effective_max_sequences',
                  'cap','seed','native_config','telemetry']
        if any(previous.get(k)!=contract[k] for k in actual):
            raise ValueError('An earlier measured mode has an incompatible arm contract')
    else:
        atomic_json(contract_path,contract)
    measurements = {}
    for mode,k,temp in MODES:
        file = args.out / f'{mode}.json'
        expected = [(q,slot,DECODE_SEED+4096*slot+q) for q in range(64) for slot in range(k)]
        if file.exists():
            rec = read_json(file)
            identity = [(r['q'],r['slot'],r['seed']) for r in rec['rows']]
            if (rec['arm']!=args.arm or rec['mode']!=mode or rec['preemptions'] or identity!=expected
                    or rec['certainty_committed_tokens']!=rec['generated_tokens']):
                raise ValueError('Cannot resume an incompatible native mode receipt')
        else:
            if engine.reset_prefix_cache() is not True:
                raise ValueError('Cannot isolate the exact native mode prefix-cache state')
            before = scheduler.num_cumulative_preemption
            raw = []
            generation = observed = 0
            service = perf_counter()
            for at in range(0,len(expected),slots):
                slab = expected[at:at+slots]
                rows,seconds,_,proof = run_slab(slab,temp,True)
                raw.extend(rows)
                generation += seconds
                observed += proof['captured_decode_tokens']
                atomic_json(args.out/'status.json',{'state':'EVAL','mode':mode,'tickets':len(expected),'decoded':len(raw)})
            service = perf_counter()-service
            tokens = sum(r['tokens'] for r in raw)
            if scheduler.num_cumulative_preemption!=before or observed!=tokens:
                raise ValueError('Native stage failed no-preemption or full committed-token certainty gate')
            by_q = defaultdict(list)
            for row in raw:
                row.update(grade(row['text'],dev[row['q']]))
                by_q[row['q']].append(row)
            questions = [ballot_metrics(by_q[q]) | {'q':q,'source_row_id':dev[q]['source_row_id']} for q in range(64)]
            rec = {'status':'COMPLETE','arm':args.arm,'mode':mode,'rows':raw,'questions':questions,
                   'service_wall_s':service,'generation_wall_s':generation,'generated_tokens':tokens,
                   'certainty_committed_tokens':observed,'preemptions':0}
            atomic_json(file,rec)
        measurements[mode] = {'receipt_sha256':digest(file),'generated_tokens':rec['generated_tokens'],
            'service_wall_s':rec['service_wall_s'],'preemptions':rec['preemptions'],
            'official_verify_first_pct':100*sum(r['official_verified_coverage'] for r in rec['questions'])/64,
            'archive_plurality_pct':100*sum(r['winner_correct'] for r in rec['questions'])/64,
            'official_plurality_pct':100*sum(r['official_plurality_representative_correct'] for r in rec['questions'])/64,
            'certainty_tie_official_pct':100*sum(r['certainty_tie_author_verified'] for r in rec['questions'])/64,
            'offline_chronological_verify_mean_calls':sum(r['official_verify_first_calls'] for r in rec['questions'])/64,
            'offline_certainty_verify_mean_calls':sum(r['ranked_verify_first_calls'] for r in rec['questions'])/64,
            'offline_chronological_verify_tokens':sum(r['official_verify_first_tokens'] for r in rec['questions']),
            'offline_certainty_verify_tokens':sum(r['ranked_verify_first_tokens'] for r in rec['questions'])}
        print(args.arm,mode,measurements[mode],flush=True)
    atomic_json(args.out/'summary.json',{'status':'COMPLETE','contract_sha256':digest(contract_path),'modes':measurements})
    atomic_json(args.out/'status.json',{'state':'COMPLETE'})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('dev','model','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--adapter',type=Path)
    p.add_argument('--merged',type=Path)
    p.add_argument('--gpu-uuid',required=True)
    p.add_argument('--arm',choices=('base',*DEPTH),required=True)
    evaluate(p.parse_args())


if __name__ == '__main__':
    main()
