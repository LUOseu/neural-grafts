#!/usr/bin/env python3
"""Train the official all-layer PEFT control on the frozen Turn37 support DPO pairs."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from formal_discovery import atomic_json, digest, read_json

PEFT_COMMIT = '3c7b6e7f0252cb18386d86b056a9b100a8160792'
MODEL_CONFIG = '7463bb0ea78315365e6c6b74de4e73bbcc8359dfb0c5a737584e077d42c0b03c'
GPU_UUID = 'GPU-c2315efa-1eda-22b3-3fea-3afe285fa62a'
BETA = .1
LR = (5e-5,1e-4)
EPOCHS = (1,2)
RANK, ALPHA = 8,16
LORA_TARGETS = ('q_proj','v_proj')
SEED = 372613
MAX_PAIRED_COMPLETION = 1536
LM_HEAD_ROWS = 64
KL_LIMIT = .05
AUDIT_POSITIONS = 16


def completion_region(prompt, continuation):
    if not prompt or not continuation:
        raise ValueError('Prompt and completion must both be nonempty')
    return prompt+continuation[:-1],continuation,len(prompt)-1


def validation_key(record):
    return record['question_equal_dpo_loss'],record['epoch'],record['lr']


def summarize_validation(margins, *, beta=BETA):
    groups = defaultdict(list)
    for q,delta in margins:
        if not math.isfinite(delta):
            raise ValueError('Non-finite DPO reference-relative margin')
        groups[q].append(delta)
    if not groups:
        raise ValueError('Support calibration has no legal preference pairs')
    loss = [float(np.logaddexp(0,-beta*np.asarray(v)).mean()) for v in groups.values()]
    rank = [sum(float(d>0)+.5*float(d==0) for d in v)/len(v) for v in groups.values()]
    return {'questions':len(groups),'pairs':len(margins),'question_equal_dpo_loss':float(np.mean(loss)),
            'question_equal_pair_win_rate':float(np.mean(rank))}


def support_protocol(questions):
    fit,cal = ({}, {})
    bank = []
    for row in questions:
        tickets = {t['slot']:t for t in row['tickets']}
        question = row['source_row_id']
        prompt = row['prompt_token_ids']
        pairs = []
        for good,bad in row['pairs']:
            a,b = tickets[good],tickets[bad]
            if (not a['correct'] or b['correct'] or a['finish_reason']!='stop' or b['finish_reason']!='stop'
                    or not 1<=len(a['token_ids'])<=MAX_PAIRED_COMPLETION
                    or not 1<=len(b['token_ids'])<=MAX_PAIRED_COMPLETION):
                raise ValueError('A preference pair violates the frozen eligibility or natural stopping rule')
            pairs.append((good,bad,a['token_ids'],b['token_ids']))
        if len({slot for p in pairs for slot in p[:2]})!=2*len(pairs):
            raise ValueError('Frozen DPO pairs reused a trajectory')
        destination = fit if row['split']=='fit' else cal
        if pairs:
            destination[question] = (prompt,pairs)
        if row['split']=='calibration':
            ticket = tickets[min(tickets)]
            ids = ticket['token_ids']
            if not ids:
                raise ValueError('Calibration audit ticket has an empty completion')
            count = min(AUDIT_POSITIONS,len(ids))
            positions = [0] if count==1 else [i*(len(ids)-1)//(count-1) for i in range(count)]
            bank.append((row['q'],ticket['slot'],positions,prompt,ids))
    if len(bank)!=24 or sum(len(p) for _,p in (*fit.values(),*cal.values()))!=88:
        raise ValueError('Expected exactly the frozen support-only 24 calibration questions and 88 full pairs')
    return fit,cal,bank


def verify_environment(args):
    import peft
    import torch
    import transformers

    stamp = read_json(args.peft_receipt)
    if (stamp['commit']!=PEFT_COMMIT or peft.__version__!='0.15.2' or
            not Path(peft.__file__).resolve().is_relative_to(args.peft_source.resolve())):
        raise ValueError('The training package must be pinned upstream official PEFT v0.15.2')
    for key,sha in stamp['sha256'].items():
        if digest(args.peft_source/key)!=sha:
            raise ValueError(f'PEFT package source drift: {key}')
    expected_config=getattr(args,'expected_model_sha',None) or MODEL_CONFIG
    if digest(args.model/'config.json')!=expected_config:
        raise ValueError('Checkpoint configuration differs from its pinned model digest')
    return torch,peft,transformers


class Objective:
    def __init__(self,torch,model,device):
        self.torch,self.model,self.device = torch,model,device
        self.base = model.get_base_model()
        self.head = self.base.get_output_embeddings()
        from torch.utils.checkpoint import checkpoint
        self.checkpoint = checkpoint

    def hidden(self,tokens):
        ids = self.torch.tensor([tokens],device=self.device,dtype=self.torch.long)
        return self.base.model(input_ids=ids,use_cache=False).last_hidden_state[0]

    def log_probability(self,prompt,continuation):
        torch = self.torch
        ids,targets,start = completion_region(prompt,continuation)
        hidden = self.hidden(ids)[start:]
        labels = torch.tensor(targets,device=self.device,dtype=torch.long)
        if len(hidden)!=len(labels):
            raise RuntimeError('Completion CE must align each target with its immediately preceding state')

        def loss(states,next_ids):
            return -torch.nn.functional.cross_entropy(self.head(states).float(),next_ids,reduction='sum')

        parts = []
        for index in range(0,len(labels),LM_HEAD_ROWS):
            span=slice(index,index+LM_HEAD_ROWS)
            args=(hidden[span],labels[span])
            parts.append(self.checkpoint(loss,*args,use_reentrant=False) if torch.is_grad_enabled() else loss(*args))
        return torch.stack(parts).sum()

    def difference(self,prompt,a,b):
        return self.log_probability(prompt,a)-self.log_probability(prompt,b)

    def bank_logits(self,prompt,ids,positions):
        target = self.torch.tensor([len(prompt)-1+p for p in positions],device=self.device,dtype=self.torch.long)
        return self.head(self.hidden(prompt+ids[:max(positions)])[target]).float()


def tokenize_count(groups):
    return sum((2*len(prompt)+len(a)+len(b)) for prompt,pairs in groups.values() for _,_,a,b in pairs)


def pair_id(question,good,bad):
    return f'{question}|{good}|{bad}'


def reference_scores(objective,model,questions,bank):
    torch = objective.torch
    model.eval()
    pairs,base = {},[]
    with torch.inference_mode(),model.disable_adapter():
        for question,(prompt,records) in questions.items():
            for good,bad,a,b in records:
                pairs[pair_id(question,good,bad)] = float(objective.difference(prompt,a,b).item())
        for *_,positions,prompt,ids in bank:
            logits = objective.bank_logits(prompt,ids,positions)
            base.append(torch.log_softmax(logits,dim=-1).cpu())
    return pairs,base


def policy_kl(objective,bank,base):
    torch = objective.torch
    question = []
    with torch.no_grad():
        for (_,_,positions,prompt,ids),ref in zip(bank,base):
            logp = torch.log_softmax(objective.bank_logits(prompt,ids,positions),dim=-1)
            forward = (logp.exp()*(logp-ref.to(logp.device))).sum(dim=-1).clamp_min(0)
            question.append(float(forward.mean().item()))
    return {'direction':'KL(policy||frozen_base), raw full vocabulary, question-equal',
            'mean_nats':float(np.mean(question)),'max_question_nats':max(question),'question_means':question}


def calibration(objective,model,groups,refs,bank,base):
    model.eval()
    with objective.torch.no_grad():
        margins = [(q,float(objective.difference(prompt,a,b))-refs[pair_id(q,g,bad)])
                   for q,(prompt,records) in groups.items() for g,bad,a,b in records]
        return summarize_validation(margins)|{'calibration_kl':policy_kl(objective,bank,base)}


def train_epoch(objective,model,groups,refs,optimizer,epoch,updates,params):
    torch = objective.torch
    model.train()
    order = list(groups)
    random.Random(SEED+epoch).shuffle(order)
    if not 1<=updates<=len(order):
        raise ValueError('Invalid frozen whole-question gradient accumulation horizon')
    loss_total = 0.
    for step in range(updates):
        group = order[step*len(order)//updates:(step+1)*len(order)//updates]
        optimizer.zero_grad(set_to_none=True)
        for q in group:
            prompt,records = groups[q]
            for g,bad,a,b in records:
                margin = objective.difference(prompt,a,b)-refs[pair_id(q,g,bad)]
                loss = -torch.nn.functional.logsigmoid(BETA*margin)
                if not torch.isfinite(loss):
                    raise ArithmeticError('Non-finite DPO training objective')
                (loss/(len(group)*len(records))).backward()
                loss_total += float(loss.detach())/len(records)
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        optimizer.step()
    return loss_total/len(order)


def gpu_peak(torch):
    torch.cuda.synchronize()
    return {'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved()}


def run(args):
    from turn37_data import load_data

    if digest(args.bank)!=args.bank_sha256:
        raise ValueError('Turn37 support-only dataset hash mismatch before parsing')
    prepared = load_data(args.bank)
    fit,cal,bank = support_protocol(prepared['questions'])
    full = fit|cal
    args.out.mkdir(parents=True,exist_ok=True)
    model_config = read_json(args.model/'config.json')
    torch,peft,transformers = verify_environment(args)
    if model_config['num_hidden_layers']!=28:
        raise ValueError('The full-depth PEFT reference requires all 28 Qwen blocks')
    positions = [[q,slot,offsets] for q,slot,offsets,_,_ in bank]
    bank_fingerprint = hashlib.sha256(json.dumps(positions,separators=(',',':')).encode()).hexdigest()
    freeze = {'scope':'support96/24 calibration then full120 fit, no dev/locked inputs',
              'bank_sha256':args.bank_sha256,'model_config_sha256':MODEL_CONFIG,'peft_commit':PEFT_COMMIT,
              'versions':{'peft':peft.__version__,'transformers':transformers.__version__,'torch':str(torch.__version__)},
              'reference':'Same frozen BF16 backbone with official adapter disabled, no second copy',
              'rank':RANK,'alpha':ALPHA,'targets':list(LORA_TARGETS),'depth':28,'lr':list(LR),'pilot_epochs':list(EPOCHS),
              'beta':BETA,'optimization':'AdamW, per-question equal loss, frozen pass/update horizon, grad clip 1',
              'pairs_total':88,'length_rule':'all full native completion IDs, no truncation or synthetic EOS',
              'fit_questions_with_pairs':len(fit),'calibration_questions_with_pairs':len(cal),
              'audit_plan':positions,'audit_plan_sha256':bank_fingerprint,
              'fit_pair_sequence_tokens_per_epoch':tokenize_count(fit),'full_pair_sequence_tokens_per_epoch':tokenize_count(full),
              'calibration_kl_limit':KL_LIMIT,'runner_sha256':digest(Path(__file__))}
    path = args.out/'contract.json'
    if path.exists() and read_json(path)!=freeze:
        raise ValueError('Frozen PEFT run contract changed')
    atomic_json(path,freeze)
    if args.preflight:
        return
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=GPU_UUID or torch.cuda.device_count()!=1:
        raise ValueError('Full-layer PEFT experiment needs the reserved BKS GPU3')
    if (args.out/'summary.json').is_file():
        raise ValueError('Finished PEFT run already exists')
    job_start = perf_counter()
    torch.manual_seed(SEED)
    device = torch.device('cuda:0')
    base_model = transformers.AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,
        attn_implementation='sdpa',device_map={'':str(device)},local_files_only=True)
    base_model.requires_grad_(False)
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    base_model.enable_input_require_grads()
    config = peft.LoraConfig(r=RANK,lora_alpha=ALPHA,lora_dropout=0.,bias='none',
                             target_modules=list(LORA_TARGETS),task_type='CAUSAL_LM')
    model = peft.get_peft_model(base_model,config)
    expected = {f'model.layers.{i}.self_attn.{target}' for i in range(28) for target in LORA_TARGETS}
    actual = {name for name,mod in model.get_base_model().named_modules() if hasattr(mod,'lora_A')}
    params = [p for p in model.parameters() if p.requires_grad]
    if actual!=expected or any(p.requires_grad and 'lora_' not in name for name,p in model.named_parameters()):
        raise RuntimeError('Unexpected trainable tensors or incomplete 28-block PEFT footprint')
    objective = Objective(torch,model,device)
    initial = {k:v.detach().cpu().clone() for k,v in peft.get_peft_model_state_dict(model).items()}
    params_count = sum(p.numel() for p in params)
    model_setup_s = perf_counter()-job_start
    atomic_json(args.out/'progress.json',{'status':'REFERENCE','trainable_parameters':params_count})
    ref_start = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    refs,kl_refs = reference_scores(objective,model,full,bank)
    ref_peak = gpu_peak(torch)
    ref_wall = perf_counter()-ref_start
    atomic_json(args.out/'reference.json',{'bank_sha256':args.bank_sha256,'pair_reference_logratios':refs,
          'reference_wall_s':ref_wall,'memory':ref_peak})
    smoke_start = perf_counter()
    # Check full-context train memory without spending an optimizer step or changing the adapter.
    q,(prompt,p) = max(full.items(),key=lambda item: max(len(a)+len(b)+2*len(item[1][0]) for _,_,a,b in item[1][1]))
    good,bad,a,b = max(p,key=lambda pair:len(pair[2])+len(pair[3]))
    model.train()
    model.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    baseline_loss = -torch.nn.functional.logsigmoid(BETA*(objective.difference(prompt,a,b)-refs[pair_id(q,good,bad)]))
    baseline_loss.backward()
    smoke_peak = gpu_peak(torch)
    if not any(p.grad is not None and p.grad.abs().max().item()>0 for p in params):
        raise RuntimeError('Full-context native PEFT smoke produced no adapter gradient')
    model.zero_grad(set_to_none=True)
    atomic_json(args.out/'full_pair_smoke.json',{'status':'PASS','context_tokens':[len(prompt)+len(a),len(prompt)+len(b)],
        'memory':smoke_peak,'wall_s':perf_counter()-smoke_start,'optimizer_updates':0})
    updates = math.ceil(len(fit)/4)
    candidates = []
    for lr in LR:
        peft.set_peft_model_state_dict(model,initial)
        optimizer = torch.optim.AdamW(params,lr=lr)
        for epoch in EPOCHS:
            atomic_json(args.out/'progress.json',{'status':'PILOT','lr':lr,'epoch':epoch})
            start = perf_counter()
            torch.cuda.reset_peak_memory_stats()
            loss = train_epoch(objective,model,fit,refs,optimizer,epoch,updates,params)
            train_peak = gpu_peak(torch)
            train_wall = perf_counter()-start
            audit = perf_counter()
            metrics = calibration(objective,model,cal,refs,bank,kl_refs)
            audit_wall = perf_counter()-audit
            candidate = {'lr':lr,'epoch':epoch,'update_horizon':epoch*updates,'train_dpo_loss':loss,
                     'train_wall_s':train_wall,'audit_wall_s':audit_wall,'train_memory':train_peak}|metrics
            candidates.append(candidate)
            atomic_json(args.out/'pilot_results.json',candidates)
    allowed = [r for r in candidates if r['calibration_kl']['mean_nats']<=KL_LIMIT]
    if not allowed:
        atomic_json(args.out/'summary.json',{'status':'BLOCKED_SUPPORT_KL','candidates':candidates,
                                             'contract_sha256':digest(path),'reference_wall_s':ref_wall})
        return
    best = min(allowed,key=validation_key)
    atomic_json(args.out/'frozen_choice.json',best)
    peft.set_peft_model_state_dict(model,initial)
    optimizer = torch.optim.AdamW(params,lr=best['lr'])
    refit = []
    for epoch in range(1,best['epoch']+1):
        atomic_json(args.out/'progress.json',{'status':'FULL120_REFIT','epoch':epoch,'of':best['epoch']})
        start = perf_counter()
        torch.cuda.reset_peak_memory_stats()
        loss = train_epoch(objective,model,full,refs,optimizer,epoch,updates,params)
        peak = gpu_peak(torch)
        refit.append({'epoch':epoch,'optimizer_updates':updates,'wall_s':perf_counter()-start,
                      'train_dpo_loss':loss,'memory':peak})
    model.eval()
    final_kl = policy_kl(objective,bank,kl_refs)
    checkpoint = args.out/'checkpoints/peft'
    model.save_pretrained(checkpoint,safe_serialization=True)
    sha = {p.name:digest(p) for p in sorted(checkpoint.iterdir()) if p.is_file()}
    elapsed = perf_counter()-job_start
    atomic_json(args.out/'summary.json',{'status':'COMPLETE','contract_sha256':digest(path),'best_choice':best,
        'fit_refit_candidate_steps_total':sum(updates for _ in candidates)+best['update_horizon'],
        'full120_refit':refit,'refit_kl_calibration_prompts_also_in_full_fit':final_kl,
        'refit_kl_in_band':final_kl['mean_nats']<=KL_LIMIT,'official_adapter_export':str(checkpoint),
        'adapter_sha256':sha,'trainable_parameters':params_count,'targeted_modules':sorted(actual),
        'model_setup_s':model_setup_s,'reference_wall_s':ref_wall,'optimizer_update_horizon':best['update_horizon'],
        'wall_s':elapsed,'allocated_one_card_gpu_h':elapsed/3600,'gpu_uuid':GPU_UUID})
    atomic_json(args.out/'progress.json',{'status':'COMPLETE'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('bank','model','peft-receipt','peft-source','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--bank-sha256',required=True)
    parser.add_argument('--preflight',action='store_true')
    run(parser.parse_args())


if __name__=='__main__':
    main()
