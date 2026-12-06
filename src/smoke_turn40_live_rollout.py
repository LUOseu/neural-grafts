#!/usr/bin/env python3
"""Exercise two actual adapter updates and verify the rollout never uses stale weights."""

import argparse
import hashlib
from pathlib import Path
import os
import subprocess
from time import perf_counter

from formal_discovery import atomic_json, digest, read_json
from turn40_rollout import CurrentPolicyRollout, left_pad

GPU_UUID = 'GPU-c2315efa-1eda-22b3-3fea-3afe285fa62a'
MODEL_SHA = '7463bb0ea78315365e6c6b74de4e73bbcc8359dfb0c5a737584e077d42c0b03c'
SUPPORT_SHA = '733ca0c554e9e446dd0eb5c9c0e4163e1d717df941309eaacbe4f4637b4319d5'
TARGETS = ['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']


def digest_tensors(torch, values):
    h = hashlib.sha256()
    for name, x in values:
        h.update(name.encode())
        b = x.detach().cpu().contiguous().view(torch.uint8).numpy()
        h.update(memoryview(b))
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ('model','support','out'):
        ap.add_argument(f'--{key}',type=Path,required=True)
    args = ap.parse_args()

    from peft import LoraConfig,get_peft_model
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer

    gpu = subprocess.check_output(['nvidia-smi','--id=3','--query-gpu=uuid,memory.used','--format=csv,noheader,nounits'],text=True)
    uuid,used = [token.strip() for token in gpu.split(',')]
    if (os.environ.get('CUDA_VISIBLE_DEVICES')!='3' or uuid!=GPU_UUID or int(used)>=500 or torch.cuda.device_count()!=1
            or f'GPU-{torch.cuda.get_device_properties(0).uuid}'!=GPU_UUID):
        raise ValueError('Expected assigned idle BKS physical GPU3')
    if digest(args.model/'config.json')!=MODEL_SHA or digest(args.support)!=SUPPORT_SHA:
        raise ValueError('Expected the signed Qwen checkpoint and support-only manifest')
    bank = read_json(args.support)
    if set(bank)!= {'support','provenance'}:
        raise ValueError('The smoke loads only the standalone support panel')
    data = bank['support'][:2]
    args.out.mkdir(parents=True,exist_ok=True)
    atomic_json(args.out/'status.json',{'status':'LOADING'})
    start = perf_counter()
    torch.manual_seed(404003)
    tok = AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,device_map={'':'cuda'},
                                               attn_implementation='sdpa',local_files_only=True)
    policy = get_peft_model(base,LoraConfig(r=16,lora_alpha=32,target_modules=TARGETS,lora_dropout=0,
                                            bias='none',task_type='CAUSAL_LM'))
    policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    prompts = [list(tok.apply_chat_template(row['messages'],add_generation_prompt=True,tokenize=True)) for row in data]
    trainable = [(name,p) for name,p in policy.named_parameters() if p.requires_grad]
    sample_base = next((name,p) for name,p in policy.named_parameters() if not p.requires_grad and p.numel()>100)
    if (not trainable or any('.lora_' not in name for name,_ in trainable)
            or len(trainable)!=28*len(TARGETS)*2):
        raise ValueError('Expected seven projection rank16 PEFT in exactly all 28 Qwen blocks')
    fixed_hash = digest_tensors(torch,[sample_base])
    opt = torch.optim.AdamW([p for _,p in trainable],lr=.0003,weight_decay=0,foreach=False)
    sampler = CurrentPolicyRollout(policy,temperature=.8,max_sequences=16)
    template = torch.tensor([prompts[0]],dtype=torch.long,device='cuda')

    def prefill(batch,mask):
        policy.eval()
        with torch.no_grad():
            p = (mask.cumsum(-1)-1).clamp_min(0)
            z=policy(input_ids=batch,attention_mask=mask,position_ids=p,use_cache=True,logits_to_keep=1).logits[:,-1].float()
        return (z/.8).log_softmax(-1)

    ids,mask = left_pad(prompts,8,sampler.pad)
    ids,mask = (torch.tensor(x,device='cuda') for x in (ids,mask))
    previous_post = None
    previous_groups = None
    previous_logits = None
    records = []
    for index in range(3):
        atomic_json(args.out/'status.json',{'status':'UPDATED_POLICY_SMOKE','completed_updates':index})
        before = digest_tensors(torch,trainable)
        if previous_post is not None and previous_post != before:
            raise RuntimeError('The same live adapter should equal the last optimizer state exactly')
        groups = sampler.groups(prompts,404104,8,32)
        expected = prefill(ids,mask)
        first_ids = torch.tensor([t[0][0] for group in groups for t in group],device='cuda')
        behavior = torch.tensor([t[2][0] for group in groups for t in group],device='cuda')
        first_diff = float((expected.gather(1,first_ids[:,None])[:,0]-behavior).abs().max())
        if first_diff > .0001:
            raise RuntimeError('Rollout behavior values differ from actual live same-batch full-vocab prefill')
        delta = float((expected - previous_logits).abs().max()) if previous_logits is not None else None
        changed = sum(a[0]!=b[0] for ga,gb in zip(groups,previous_groups) for a,b in zip(ga,gb)) if previous_groups is not None else None
        if index and (delta <= 0 or changed < 1):
            raise RuntimeError('Identical rollout seed did not reflect updated policy logits and draws')
        receipt = {'live_parameter_sha256':before,'completed_updates_before_rollout':index,
                   'max_abs_first_behavior_logprob_error':first_diff,'same_seed_changed_from_previous':changed,
                   'max_abs_prefill_change_from_previous':delta,'rollout':sampler.last_stats,
                   'source_row_ids':[q['source_row_id'] for q in data],'groups':groups}
        previous_logits,previous_groups = expected,groups
        if index < 2:
            # Deliberate machine-check intervention. This is not a GRPO reward
            # optimization result and cannot be confused with a selected policy.
            policy.train()
            opt.zero_grad(set_to_none=True)
            z=policy(input_ids=template,use_cache=False,logits_to_keep=1).logits[:,-1].float()
            target=(int(z.argmax(-1).item())+123) % z.shape[-1]
            loss=-((z/.8).log_softmax(-1)[0,target])
            loss.backward()
            grad=float(torch.nn.utils.clip_grad_norm_([p for _,p in trainable],1.))
            opt.step()
            previous_post=digest_tensors(torch,trainable)
            if previous_post==before or not grad>0:
                raise RuntimeError('The deterministic optimizer intervention changed no adapter parameter')
            receipt.update(post_step_parameter_sha256=previous_post,intervention_target=target,
                           intervention_gradient_norm=grad)
        records.append(receipt)
        atomic_json(args.out/f'after_{index}_updates.json',receipt)
    if digest_tensors(torch,[sample_base])!=fixed_hash:
        raise RuntimeError('A frozen base sample was modified')
    torch.cuda.synchronize()
    atomic_json(args.out/'summary.json',{'status':'COMPLETE','scope':'Two genuine optimizer interventions for live-policy ABI only. No quality or GRPO efficacy claim.',
        'gpu_uuid':GPU_UUID,'base_sample_sha256':fixed_hash,'source_support_sha256':SUPPORT_SHA,'trainable_lora_tensors':len(trainable),
        'trainable_params':sum(p.numel() for _,p in trainable),'rollout_source_sha256':digest(Path(__file__).with_name('turn40_rollout.py')),
        'torch_version':torch.__version__,'total_allocated_gpu_wall_s':perf_counter()-start,
        'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
        'rollout_checks':[{k:v for k,v in row.items() if k!='groups'} for row in records],
        'receipt_sha256':{f'after_{i}_updates.json':digest(args.out/f'after_{i}_updates.json') for i in range(3)}})
    atomic_json(args.out/'status.json',{'status':'COMPLETE'})


if __name__ == '__main__':
    main()
