#!/usr/bin/env python3
"""Raw policy-to-base KL for merged checkpoints on the shared support24/384 plan."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

from formal_discovery import atomic_json
from turn37_data import load_data
from turn39_checkpoint_merge import MANIFEST, PATCH, file_sha256, tensor_sha256, verify_overlay

BANK_SHA = 'ac0e2ac0f758ec0e617a8f3dba9a1cc2db475ef0698da10def956b81edbaea25'
PLAN_SHA = '4de5afdf935172ad5e5d56027b2cd2b7342221000e17684a396f6c598b81988a'
GPU_UUIDS = {2:'GPU-12f867e4-0321-d796-ac8d-d5e97883d1f0',
             3:'GPU-c2315efa-1eda-22b3-3fea-3afe285fa62a'}


def common_plan(bank):
    ordered = []
    for q in bank['questions']:
        if q['split'] != 'calibration':
            continue
        ticket = min(q['tickets'], key=lambda r: r['slot'])
        n = len(ticket['token_ids'])
        count = min(n, 16)
        positions = [i * (n - 1) // (count - 1) for i in range(count)] if count > 1 else [0]
        ids = q['prompt_token_ids'] + ticket['token_ids'][:-1]
        ordered.append({'q':q['q'], 'slot':ticket['slot'], 'source_row_id':q['source_row_id'],
                        'input_ids':ids, 'positions':positions, 'prompt_tokens':len(q['prompt_token_ids'])})
    triples = [[r['q'], r['slot'], r['positions']] for r in ordered]
    sha = hashlib.sha256(json.dumps(triples, separators=(',',':')).encode()).hexdigest()
    if len(ordered)!=24 or sum(len(r['positions']) for r in ordered)!=384 or sha!=PLAN_SHA:
        raise ValueError('Expected the same frozen lowest-slot support24/384 plan as dynamic training audit')
    return ordered, sha


def read_hiddens(torch, model, seqs, pad):
    grouped = sorted(seqs, key=lambda r:(len(r['input_ids']),r['q']))
    observations = {}
    with torch.no_grad():
        for start in range(0,len(grouped),4):
            batch = grouped[start:start+4]
            width = max(len(r['input_ids']) for r in batch)
            data = torch.full((len(batch),width),pad,dtype=torch.long,device='cuda')
            mask = torch.zeros_like(data)
            for i,r in enumerate(batch):
                tokens = r['input_ids']
                data[i,:len(tokens)] = torch.tensor(tokens, dtype=torch.long)
                mask[i,:len(tokens)] = 1
            latent = model.model(input_ids=data, attention_mask=mask, use_cache=False).last_hidden_state
            for i,r in enumerate(batch):
                indices = [r['prompt_tokens'] - 1 + offset for offset in r['positions']]
                observations[r['q']] = latent[i,indices].contiguous()
    return observations


def distribution(torch, lm_head, hidden, extra_exit=None):
    with torch.no_grad():
        z = lm_head(hidden).float()
        if extra_exit is not None:
            a,b = extra_exit
            z = z + ((hidden.float() @ a) @ b)
        return z.log_softmax(-1).cpu()


def forward_kl(torch, lm_head, hidden, original, plan, extra_exit=None):
    rows = []
    for point in plan:
        q = point['q']
        first, second = distribution(torch,lm_head,hidden[q],extra_exit), original[q]
        kl = (first.exp() * (first - second)).sum(-1)
        if not torch.isfinite(kl).all() or float(kl.min()) < -.0001:
            raise ValueError(f'Common KL failed its finite/full-vocab check at {q}')
        values = kl.clamp_min(0.).tolist()
        rows.append({key:point[key] for key in ('q','slot','source_row_id','positions')} | {
            'policy_to_base_kl_per_token_nats':values,'question_mean_nats':sum(values)/len(values)})
    means = torch.as_tensor([r['question_mean_nats'] for r in rows],dtype=torch.float64)
    return {'question_equal_mean_nats':float(means.mean()),'question_p95_nats':float(means.quantile(.95)),
            'question_max_nats':float(means.max()),'questions':rows}


def patch_weights(torch, model, directory, proof):
    from safetensors import safe_open

    old = {}
    with torch.no_grad(),safe_open(directory/PATCH,framework='pt',device='cpu') as f:
        for name,meta in proof['targets'].items():
            param = model.get_parameter(name)
            base, derivative = param.detach().cpu(),f.get_tensor(name)
            if tensor_sha256(base)!=meta['base_tensor_sha256'] or tensor_sha256(derivative)!=meta['merged_tensor_sha256']:
                raise ValueError(f'Common KL overlay is missing exact source/delta bytes for {name}')
            old[name] = base
            param.copy_(derivative.to(param.device))
    return old


def run(args):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer

    expected_uuid = GPU_UUIDS[args.gpu]
    uuid,used = [s.strip() for s in subprocess.check_output(
        ['nvidia-smi',f'--id={args.gpu}','--query-gpu=uuid,memory.used','--format=csv,noheader,nounits'],text=True).split(',')]
    if (os.environ.get('CUDA_VISIBLE_DEVICES')!=str(args.gpu) or uuid!=expected_uuid or int(used)>=500 or torch.cuda.device_count()!=1
            or f'GPU-{torch.cuda.get_device_properties(0).uuid}'!=expected_uuid):
        raise ValueError('Expected the idle, physically leased BKS audit device')
    if file_sha256(args.bank)!=BANK_SHA:
        raise ValueError('Only the original frozen support-only bank may be used')
    original = args.base.resolve(strict=True)
    plan, sha = common_plan(load_data(args.bank))
    start = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(original,local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(original,torch_dtype=torch.bfloat16,device_map={'':'cuda'},
                                                attn_implementation='sdpa',local_files_only=True).eval()
    model.requires_grad_(False)
    lm_head = model.get_output_embeddings()
    if lm_head.weight.dtype != torch.bfloat16:
        raise ValueError('Expected the registered BF16 exit projection for the support audit')
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    base_h = read_hiddens(torch, model, plan, pad)
    base = {q:distribution(torch,lm_head,h) for q,h in base_h.items()}
    del base_h
    joined = None
    if args.joint_head:
        ckpt = torch.load(args.joint_head,weights_only=True,map_location='cpu')
        a,b = (ckpt[k].float().cuda() for k in ('A','B'))
        if ckpt['kind']!='rank' or tuple(a.shape)!=(3584,32) or tuple(b.shape)!=(32,152064):
            raise ValueError('Expected the same frozen rank32 joint exit')
        joined = a,b
    report = {'status':'RUNNING','dtype':'HF BF16 SDPA frozen model and merged tensors; raw T=1 full FP32 normalization',
              'plan_sha256':sha,'bank_sha256':BANK_SHA,'gpu_uuid':expected_uuid,
              'baseline_setup_and_reference_gpu_s':perf_counter()-start,'arms':{}}
    atomic_json(args.out, report)
    for name,folder in (p.split('=',1) for p in args.overlay):
        t = perf_counter()
        directory = Path(folder).resolve(strict=True)
        proof,_ = verify_overlay(directory)
        if Path(proof['inputs']['base'])!=original:
            raise ValueError('Each merged KL arm must use the same physical Qwen checkpoint')
        old = patch_weights(torch,model,directory,proof)
        h = read_hiddens(torch, model, plan, pad)
        result = forward_kl(torch,lm_head,h,base,plan)
        arm = {'overlay_manifest_sha256':file_sha256(directory/MANIFEST),'forward_kl':result}
        if name == 'joint_tail' and joined is not None:
            arm['same_tail_plus_exit'] = forward_kl(torch,lm_head,h,base,plan,joined)
            arm['exit_checkpoint_sha256'] = file_sha256(args.joint_head)
        with torch.no_grad():
            for key,value in old.items():
                param = model.get_parameter(key)
                param.copy_(value.to(param.device))
        del old,h
        arm['allocated_gpu_s'] = perf_counter()-t
        report['arms'][name] = arm
        atomic_json(args.out,report)
        print(name,result['question_equal_mean_nats'],arm.get('same_tail_plus_exit',{}).get('question_equal_mean_nats'),flush=True)
    report.update(status='COMPLETE',allocated_gpu_s=perf_counter()-start)
    atomic_json(args.out,report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('base','bank','out'):
        p.add_argument(f'--{key}',type=Path,required=True)
    p.add_argument('--overlay',action='append',required=True)
    p.add_argument('--joint-head',type=Path)
    p.add_argument('--gpu',type=int,choices=(2,3),default=2)
    run(p.parse_args())


if __name__=='__main__':
    main()
