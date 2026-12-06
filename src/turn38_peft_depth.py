#!/usr/bin/env python3
"""Official all-layer and last-two-layer PEFT depth references on Turn38 support only."""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from formal_discovery import atomic_json, digest, read_json
from turn37_exit_heads import checkpoint as exit_checkpoint, initialize as init_exit
from turn37_peft_dpo import (ALPHA, AUDIT_POSITIONS, GPU_UUID, LM_HEAD_ROWS, MAX_PAIRED_COMPLETION,
                            LORA_TARGETS, MODEL_CONFIG, Objective, PEFT_COMMIT, RANK, completion_region,
                            gpu_peak, policy_kl, summarize_validation, verify_environment)

BETA_EFF = 10.
PILOT_EPOCHS = 2
HORIZON_Q_PER_STEP = 4
LR = 3e-4
EXIT_LR = .0015
EXIT_RANK = 32
SEED = 382613
KL_WINDOW = (.005,.03)
KL_LIMIT = .05
AUDIT_SHA = '4de5afdf935172ad5e5d56027b2cd2b7342221000e17684a396f6c598b81988a'
ARMS = ('full_peft','last2_exit32')


def depth_targets(arm):
    if arm not in ARMS:
        raise ValueError('Unknown frozen PEFT depth arm')
    span = range(28) if arm=='full_peft' else range(26,28)
    return {f'model.layers.{i}.self_attn.{name}' for i in span for name in LORA_TARGETS}


def loss_and_ticket_grad(policy,base,pairs):
    """Exact DPO derivative wrt current per-ticket mean next-token log probabilities."""
    if not pairs or any(g==b or g not in policy or b not in policy or g not in base or b not in base for g,b in pairs):
        raise ValueError('A question requires legal and scored positive/negative pairs')
    deltas = np.asarray([BETA_EFF*((policy[g]-base[g])-(policy[b]-base[b])) for g,b in pairs],dtype=np.float64)
    if not np.isfinite(deltas).all():
        raise ArithmeticError('Non-finite DPO margin')
    grad = dict.fromkeys(policy,0.)
    slope = -BETA_EFF*np.exp(-np.logaddexp(0,deltas))/len(pairs)
    for (g,b),v in zip(pairs,slope):
        grad[g] += float(v)
        grad[b] -= float(v)
    return float(np.logaddexp(0,-deltas).mean()),grad


def pick_checkpoint(history):
    valid = [item for item in history if item['kl']['mean_nats'] <= KL_LIMIT]
    in_window = [item for item in valid if KL_WINDOW[0] <= item['kl']['mean_nats'] <= KL_WINDOW[1]]
    return min(in_window or valid,key=lambda item:(item['question_equal_dpo_loss'],item['epoch']),default=None)


def support_protocol(questions):
    fit,cal = {},{}
    bank = []
    if len(questions)!=120 or Counter(row['split'] for row in questions)!={'fit':96,'calibration':24}:
        raise ValueError('Expected isolated support96/24 in the Turn38 bank')
    for row in questions:
        tickets = {t['slot']:t for t in row['tickets']}
        prompt = row['prompt_token_ids']
        wanted = {slot for pair in row['pairs'] for slot in pair}
        seq = {slot:tickets[slot]['token_ids'] for slot in sorted(wanted)}
        pairs = [tuple(pair) for pair in row['pairs']]
        if len(set(pairs)) != len(pairs) or any(
                not tickets[g]['correct'] or tickets[b]['correct'] or any(
                    tickets[s]['finish_reason']!='stop' or not 1<=len(seq[s])<=MAX_PAIRED_COMPLETION for s in (g,b))
                for g,b in pairs):
            raise ValueError('Pair identity, natural EOS or full sequence eligibility changed')
        if pairs:
            target = fit if row['split']=='fit' else cal
            target[row['source_row_id']] = (prompt,seq,pairs)
        if row['split']=='calibration':
            t = tickets[min(tickets)]
            ids = t['token_ids']
            count = min(AUDIT_POSITIONS,len(ids))
            if count<1:
                raise ValueError('Empty KL audit ticket')
            positions = [0] if count==1 else [i*(len(ids)-1)//(count-1) for i in range(count)]
            bank.append((row['q'],t['slot'],positions,prompt,ids))
    plan = [[q,s,pos] for q,s,pos,_,_ in bank]
    sha = hashlib.sha256(json.dumps(plan,separators=(',',':')).encode()).hexdigest()
    if sha!=AUDIT_SHA or len(fit|cal)!=53:
        raise ValueError('Turn37 audit coordinate hash or the 53 supervised questions changed')
    return fit,cal,bank


class MeanObjective(Objective):
    def __init__(self,torch,model,device,exit_params):
        super().__init__(torch,model,device)
        self.exit_params = exit_params

    def logits(self,states,with_exit=True):
        value = self.head(states).float()
        if with_exit and self.exit_params:
            value = value+(states.float()@self.exit_params['A'])@self.exit_params['B']
        return value

    def mean_logp(self,prompt,continuation,*,with_exit=True):
        torch = self.torch
        ids,targets,start = completion_region(prompt,continuation)
        hidden = self.hidden(ids)[start:]
        labels = torch.tensor(targets,device=self.device,dtype=torch.long)

        def loss(states,next_ids):
            return -torch.nn.functional.cross_entropy(self.logits(states,with_exit=with_exit),next_ids,reduction='sum')

        scores = []
        for k in range(0,len(labels),LM_HEAD_ROWS):
            span = slice(k,k+LM_HEAD_ROWS)
            args = (hidden[span],labels[span])
            scores.append(self.checkpoint(loss,*args,use_reentrant=False) if torch.is_grad_enabled() else loss(*args))
        return torch.stack(scores).sum()/len(labels)

    def bank_logits(self,prompt,ids,positions,*,with_exit=True):
        selection = self.torch.tensor([len(prompt)-1+p for p in positions],device=self.device,dtype=self.torch.long)
        return self.logits(self.hidden(prompt+ids[:max(positions)])[selection],with_exit=with_exit)


def reference(objective,model,full,bank,out,reused=None):
    torch = objective.torch
    model.eval()
    with torch.inference_mode(), model.disable_adapter():
        refs = reused
        if refs is None:
            refs = {q:{s:float(objective.mean_logp(prompt,t,with_exit=False)) for s,t in seq.items()}
                    for q,(prompt,seq,_) in full.items()}
        bases = [torch.log_softmax(objective.bank_logits(prompt,t,pos,with_exit=False),dim=-1).cpu()
                 for _,_,pos,prompt,t in bank]
    atomic_json(out/'reference_scores.json',{q:{str(k):v for k,v in refs[q].items()} for q in refs})
    return refs,bases


def reused_reference(path,bank_sha,full):
    contract = read_json(path/'contract.json')
    summary = read_json(path/'summary.json')
    if (digest(path/'contract.json')!=summary['contract_sha256'] or contract['bank_sha256']!=bank_sha or
            contract['model_sha256']!=MODEL_CONFIG or contract['peft_commit']!=PEFT_COMMIT):
        raise ValueError('Previous scalar reference disagrees with frozen model or pair data')
    grades = read_json(path/'reference_scores.json')
    rows = {q:{int(k):v for k,v in values.items()} for q,values in grades.items()}
    if rows.keys()!=full.keys() or any(rows[q].keys()!=seq.keys() or not all(map(math.isfinite,rows[q].values()))
                                       for q,(_,seq,_) in full.items()):
        raise ValueError('Previous scalar reference has incomplete ticket coverage')
    return rows


def export_factors(torch,model,exit_params,root):
    folder = root/'peft'
    model.save_pretrained(folder,safe_serialization=True)
    assets = {str(p.relative_to(root.parent)):digest(p) for p in folder.iterdir() if p.is_file()}
    if exit_params:
        path = root/'exit.pt'
        torch.save(exit_checkpoint(exit_params),path)
        assets[str(path.relative_to(root.parent))] = digest(path)
    return assets


def summarize_bank(bank):
    return {'mixed_questions':len(bank),'pairs':sum(len(p) for _,_,p in bank.values()),
            'unique_tickets':sum(len(s) for _,s,_ in bank.values()),
            'logical_sequence_tokens_once_per_ticket':sum(len(prompt)+len(t)
                for prompt,seq,_ in bank.values() for t in seq.values())}


def evaluate(objective,model,cal,refs,bank,bases):
    model.eval()
    margins = []
    with objective.torch.no_grad():
        for q,(prompt,seq,pairs) in cal.items():
            current = {s:float(objective.mean_logp(prompt,t)) for s,t in seq.items()}
            margins.extend((q,(current[g]-refs[q][g])-(current[b]-refs[q][b])) for g,b in pairs)
    return summarize_validation(margins,beta=BETA_EFF)|{'kl':policy_kl(objective,bank,bases)}


def epoch_fit(objective,model,groups,refs,optimizer,nsteps,params,epoch):
    torch = objective.torch
    model.train()
    order = list(groups)
    random.Random(SEED+epoch).shuffle(order)
    loss_total,replayed,drift = 0.,0,0.
    for step in range(nsteps):
        block = order[step*len(order)//nsteps:(step+1)*len(order)//nsteps]
        optimizer.zero_grad(set_to_none=True)
        for q in block:
            prompt,seq,pairs = groups[q]
            with torch.no_grad():
                current = {s:float(objective.mean_logp(prompt,t)) for s,t in seq.items()}
            loss,derivative = loss_and_ticket_grad(current,refs[q],pairs)
            loss_total += loss
            for slot,weight in derivative.items():
                # Parameters remain fixed across the question batch. This replay computes exactly
                # the vector-Jacobian product without allocating one activation graph per pair.
                logp = objective.mean_logp(prompt,seq[slot])
                drift = max(drift,abs(float(logp.detach())-current[slot]))
                if drift>.001:
                    raise ArithmeticError('Gradient replay logits drifted from no-grad DPO coefficients')
                (logp*(weight/len(block))).backward()
                replayed += 1
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        optimizer.step()
    return {'fit_dpo_loss':loss_total/len(order),'true_ticket_gradient_replays':replayed,
            'max_mean_logp_replay_drift':drift,'optimizer_updates':nsteps}


def train(args):
    from turn38_math_pairs import load_data

    if digest(args.bank)!=args.bank_sha256:
        raise ValueError('Expected exact signed Turn38 support-only training input')
    fit,cal,bank = support_protocol(load_data(args.bank)['questions'])
    full = fit|cal
    torch,peft,transformers = verify_environment(args)
    if read_json(args.model/'config.json')['num_hidden_layers']!=28:
        raise ValueError('Depth references require the exact 28-layer Qwen checkpoint')
    args.out.mkdir(parents=True,exist_ok=True)
    contract = {'role':args.arm,'scope':'Frozen support 96/24 only; full support refit; no dev or locked input',
        'bank_sha256':args.bank_sha256,'calibration_audit_plan_sha256':AUDIT_SHA,'calibration_audit_positions':384,
        'fit':summarize_bank(fit),'calibration':summarize_bank(cal),'full':summarize_bank(full),
        'peft_commit':PEFT_COMMIT,'model_sha256':MODEL_CONFIG,'rank':RANK,'alpha':ALPHA,'targets':sorted(depth_targets(args.arm)),
        'exit_rank': EXIT_RANK if args.arm=='last2_exit32' else 0,'lora_lr':LR,
        'exit_lr':args.exit_lr if args.arm=='last2_exit32' else None,'beta_eff':BETA_EFF,'explicit_kl_loss_coef':0.,
        'score':'Mean per-token reference-relative log-ratio per full native completion; pairs averaged within q',
        'refit_candidate_rule':'One or two complete 96 fit passes; stop when raw KL reaches target; choose window-preferred lowest loss.',
        'base_reference':'Same original BF16 model with PEFT disabled and exit disabled, no second copy',
        'reserved_gpu_uuid':args.gpu_uuid,
        'kl_target_nats':list(KL_WINDOW),'kl_ceiling_nats':KL_LIMIT,'maximum_pilot_passes':PILOT_EPOCHS,
        'reused_base_reference_sha256':digest(args.reference_from/'reference_scores.json') if args.reference_from else None,
        'versions':{'peft':peft.__version__,'torch':str(torch.__version__),'transformers':transformers.__version__},
        'runner_sha256':digest(Path(__file__))}
    if (args.out/'contract.json').is_file() and read_json(args.out/'contract.json')!=contract:
        raise ValueError('Frozen training contract drift')
    atomic_json(args.out/'contract.json',contract)
    if args.preflight:
        return
    if (os.environ.get('CUDA_VISIBLE_DEVICES')!=args.gpu_uuid or torch.cuda.device_count()!=1 or
            f'GPU-{torch.cuda.get_device_properties(0).uuid}'!=args.gpu_uuid):
        raise ValueError('Training must use the one explicitly reserved physical GPU UUID')
    start = perf_counter()
    torch.manual_seed(SEED)
    device = torch.device('cuda:0')
    qwen = transformers.AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,
        attn_implementation='sdpa',device_map={'':str(device)},local_files_only=True)
    if getattr(qwen.config,'attention_dropout',0.)!=0:
        raise RuntimeError('Exact gradient replay requires deterministic dropout-free attention')
    qwen.requires_grad_(False)
    qwen.config.use_cache = False
    qwen.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    qwen.enable_input_require_grads()
    layer_config = {'layers_to_transform':[26,27],'layers_pattern':['layers']} if args.arm=='last2_exit32' else {}
    model = peft.get_peft_model(qwen,peft.LoraConfig(r=RANK,lora_alpha=ALPHA,lora_dropout=0.,bias='none',
                         target_modules=list(LORA_TARGETS),task_type='CAUSAL_LM',**layer_config))
    targets = {name for name,module in model.get_base_model().named_modules() if hasattr(module,'lora_A')}
    if targets!=depth_targets(args.arm) or any(t.requires_grad and 'lora_' not in n for n,t in model.named_parameters()):
        raise RuntimeError('PEFT trainable depth mismatch')
    exit_params = (init_exit(torch,'rank',int(qwen.config.hidden_size),int(qwen.config.vocab_size),device,rank=EXIT_RANK)
                   if args.arm=='last2_exit32' else {})
    for p in exit_params.values():
        p.requires_grad_()
    lora = [p for p in model.parameters() if p.requires_grad]
    params = [*lora,*exit_params.values()]
    initial = {k:t.detach().cpu().clone() for k,t in peft.get_peft_model_state_dict(model).items()}
    initial_exit = {k:t.detach().cpu().clone() for k,t in exit_params.items()}
    obj = MeanObjective(torch,model,device,exit_params)

    def optimizer():
        groups = [{'params':lora,'lr':LR}]
        if exit_params:
            groups.append({'params':list(exit_params.values()),'lr':args.exit_lr})
        return torch.optim.AdamW(groups)

    atomic_json(args.out/'progress.json',{'status':'REFERENCE'})
    ref_time = perf_counter()
    earlier = reused_reference(args.reference_from,args.bank_sha256,full) if args.reference_from else None
    refs,bases = reference(obj,model,full,bank,args.out,earlier)
    ref_wall = perf_counter()-ref_time
    nsteps = math.ceil(len(fit)/HORIZON_Q_PER_STEP)
    opt = optimizer()
    pilot = []
    fit_state,fit_exit = None,None
    for epoch in range(1,PILOT_EPOCHS+1):
        epoch_start = perf_counter()
        atomic_json(args.out/'progress.json',{'status':'PILOT','epoch':epoch})
        torch.cuda.reset_peak_memory_stats()
        fit_score = epoch_fit(obj,model,fit,refs,opt,nsteps,params,epoch)
        result = evaluate(obj,model,cal,refs,bank,bases)|fit_score|{'epoch':epoch,'wall_s':perf_counter()-epoch_start,
                         'memory':gpu_peak(torch),'cumulative_updates':nsteps*epoch}
        pilot.append(result)
        atomic_json(args.out/'pilot.json',pilot)
        if pick_checkpoint(pilot) is result:
            fit_state = {k:v.detach().cpu().clone() for k,v in peft.get_peft_model_state_dict(model).items()}
            fit_exit = {k:v.detach().cpu().clone() for k,v in exit_params.items()}
        if result['kl']['mean_nats']>=KL_WINDOW[0]:
            break
    best = pick_checkpoint(pilot)
    if best is None:
        atomic_json(args.out/'summary.json',{'status':'BLOCKED_PILOT_KL','pilot':pilot,'contract_sha256':digest(args.out/'contract.json')})
        return
    atomic_json(args.out/'choice.json',best)
    peft.set_peft_model_state_dict(model,fit_state)
    with torch.no_grad():
        for k,v in fit_exit.items():
            exit_params[k].copy_(v)
    pilot_artifacts = export_factors(torch,model,exit_params,args.out/'fit96_checkpoint')
    peft.set_peft_model_state_dict(model,initial)
    with torch.no_grad():
        for k,v in initial_exit.items():
            exit_params[k].copy_(v)
    opt = optimizer()
    refit = []
    for epoch in range(1,best['epoch']+1):
        epoch_start = perf_counter()
        atomic_json(args.out/'progress.json',{'status':'FULL120_REFIT','epoch':epoch,'of':best['epoch']})
        torch.cuda.reset_peak_memory_stats()
        refit.append(epoch_fit(obj,model,full,refs,opt,nsteps,params,epoch)|{'epoch':epoch,
                     'wall_s':perf_counter()-epoch_start,'memory':gpu_peak(torch)})
    model.eval()
    final = policy_kl(obj,bank,bases)
    artifacts = export_factors(torch,model,exit_params,args.out/'checkpoints')
    wall = perf_counter()-start
    atomic_json(args.out/'summary.json',{'status':'COMPLETE','arm':args.arm,'pilot':pilot,'chosen':best,'refit':refit,
        'final_support_kl':final,'final_kl_in_band':final['mean_nats']<=KL_LIMIT,'training_scope':contract['scope'],
        'checkpoint_sha256':artifacts,'fit96_checkpoint_sha256':pilot_artifacts,'contract_sha256':digest(args.out/'contract.json'),
        'lora_numel':sum(t.numel() for t in lora),'exit_numel':sum(t.numel() for t in exit_params.values()),
        'reference_wall_s':ref_wall,'allocated_gpu_h':wall/3600,'wall_s':wall,'gpu_uuid':args.gpu_uuid})
    atomic_json(args.out/'progress.json',{'status':'COMPLETE'})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ('bank','model','peft-source','peft-receipt','out'):
        cli.add_argument('--'+flag,type=Path,required=True)
    cli.add_argument('--arm',choices=ARMS,required=True)
    cli.add_argument('--gpu-uuid',default=GPU_UUID)
    cli.add_argument('--exit-lr',type=float,default=EXIT_LR)
    cli.add_argument('--reference-from',type=Path)
    cli.add_argument('--bank-sha256',required=True)
    cli.add_argument('--preflight',action='store_true')
    train(cli.parse_args())
