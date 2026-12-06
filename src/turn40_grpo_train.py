#!/usr/bin/env python3
"""Support-only grouped GRPO with official PEFT and exact raw-policy forward KL."""

import argparse
from dataclasses import dataclass
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import random
import re
import sys
import tempfile
from time import perf_counter

from formal_discovery import atomic_json, digest, read_json
from turn37_peft_dpo import PEFT_COMMIT, gpu_peak, verify_environment
from turn39_peft_cached import consume_tail, transfer
from turn40_checkpoint_merge import TAIL_DEPTHS
from turn44_core import (batch_sha, choose_layers, gradient_parity, load_gradient_reference,
                         save_gradient_reference)

GROUP_SIZE = 8
RANK = 16
ALPHA = 32
KL_BETA = .04
TEMPERATURE = .8
CLIP = .2
ADV_EPS = 1.e-4
TARGETS = ('q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj')
LM_ROWS = 32


def eligible_manifest(data, count):
    revoked = {'dev','test','locked','calibration','eval','validation'} & set(data)
    if revoked or not isinstance(data.get('support'),list) or len(data['support'])!=count:
        raise ValueError('Expected the signed training-only support manifest')
    rows = data['support']
    identifiers = [q.get('source_row_id',q.get('id',q.get('q'))) for q in rows]
    if None in identifiers or len(set(identifiers))!=len(rows):
        raise ValueError('Support identities must be present and unique')
    return rows


def group_advantages(rewards):
    mean = sum(rewards)/len(rewards)
    std = math.sqrt(sum((x-mean)**2 for x in rewards)/(len(rewards)-1))
    return [(x-mean)/(std+ADV_EPS) for x in rewards]


def optimizer_plan(count, steps, per_step, seed):
    if count<1 or steps<1 or per_step<1:
        raise ValueError('The training plan requires positive group and step counts')
    rng = random.Random(seed)
    order = []
    while len(order)<steps*per_step:
        block = list(range(count))
        rng.shuffle(block)
        order.extend(block)
    return [order[i:i+per_step] for i in range(0,steps*per_step,per_step)]


def smoke_plan(rows,question_ids,steps,support_per_step):
    if steps!=2 or support_per_step!=1 or len(set(question_ids))!=2 or len(question_ids)!=2:
        raise ValueError('Named support questions are restricted to the two one-question smoke steps')
    lookup = {str(row.get('source_row_id',row.get('id',row.get('q')))):i for i,row in enumerate(rows)}
    if any(q not in lookup for q in question_ids):
        raise ValueError('Unknown smoke support question')
    return [[lookup[q]] for q in question_ids]


def layer_targets(arm,layers):
    if arm=='full':
        return None
    return list(range(layers-TAIL_DEPTHS[arm],layers))


def gradient_energy(observations,layers):
    grouped = {i:{} for i in range(layers)}
    for name,value in observations:
        match = re.search(r'\.layers\.(\d+)\.(?:(?:self_attn|mlp)\.)?(\w+)\.lora_([AB])\.',name)
        if not match or not math.isfinite(value) or value<0:
            raise ValueError(f'Invalid LoRA gradient observation: {name}')
        layer,projection,factor = int(match[1]),match[2],match[3]
        if layer not in grouped or (projection,factor) in grouped[layer]:
            raise ValueError(f'Duplicate or unexpected gradient observation: {name}')
        grouped[layer][projection,factor] = value
    expected = {(p,f) for p in TARGETS for f in ('A','B')}
    if any(set(v)!=expected for v in grouped.values()):
        raise ValueError('Gradient spectrum must cover both factors in all seven projections per layer')
    total = math.fsum(value for row in grouped.values() for value in row.values())
    stats = []
    for layer,values in grouped.items():
        energy = math.fsum(values.values())
        stats.append({'layer':layer,'squared_norm':energy,'frobenius_norm':math.sqrt(energy),
                      'energy_fraction':energy/total if total else None,
                      'factor_squared_norm':{f:math.fsum(values[p,f] for p in TARGETS) for f in ('A','B')},
                      'projection_squared_norm':{p:values[p,'A']+values[p,'B'] for p in TARGETS}})
    return {'total_squared_norm':total,'layers':stats,
            'tail_energy_fraction':{str(n):math.fsum(row['squared_norm'] for row in stats[-n:])/total if total else None
                                    for n in range(1,layers+1)}}


def parameter_sha256(torch,parameters):
    sha = hashlib.sha256()
    for name,v in sorted(parameters.items()):
        sha.update(name.encode()+b'\0')
        sha.update(v.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return sha.hexdigest()


def exact_grpo_terms(torch, logits, reference, targets, old, advantage):
    lp = torch.log_softmax(logits.float()/TEMPERATURE,dim=-1)
    selected = lp.gather(1,targets[:,None])[:,0]
    ratio = (selected-old).exp()
    clipped = ratio.clamp(1-CLIP,1+CLIP)
    objective = -torch.minimum(ratio*advantage,clipped*advantage)
    lq = torch.log_softmax(reference.float()/TEMPERATURE,dim=-1)
    kl = (lp.exp()*(lp-lq)).sum(dim=-1)
    return objective, kl, (ratio!=clipped), (selected-old).abs()


def policy_kl_stops(value,limit):
    return not math.isfinite(value) or (limit is not None and value>limit)


def reward_plugin(path):
    spec = importlib.util.spec_from_file_location('turn40_frozen_reward',path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if not any(callable(getattr(module,name,None)) for name in ('reward','build_reward')):
        raise ValueError('The frozen task adapter must export reward or build_reward')
    return module


def prepare_prompt(tokenizer,reward,row):
    if 'prompt_token_ids' in row:
        result = row['prompt_token_ids']
    else:
        prompt = (reward.make_prompt(row) if callable(getattr(reward,'make_prompt',None)) else
                  row.get('messages',row.get('prompt')))
        if isinstance(prompt,list):
            result = tokenizer.apply_chat_template(prompt,tokenize=True,add_generation_prompt=True)
        else:
            result = tokenizer(prompt,add_special_tokens=False).input_ids
    if not result or not all(isinstance(x,int) and x>=0 for x in result):
        raise ValueError('A frozen prompt did not produce a nonempty native token prefix')
    return result


@dataclass
class Ticket:
    prompt: list
    tokens: list
    finish_reason: str
    reward: float
    advantage: float = 0.
    behavior_old: object = None
    old: object = None
    reference: object = None
    cache: object = None


class HFPolicyRollout:
    def __init__(self,torch,model,pad,max_batch):
        self.torch,self.model,self.pad,self.max_batch = torch,model,pad,max_batch
        raw = model.generation_config.eos_token_id
        self.eos = {raw} if isinstance(raw,int) else set(raw)

    def groups(self,prompts,seed,group_size,cap):
        torch = self.torch
        torch.manual_seed(seed)
        dev = self.model.device
        rows = [list(p) for p in prompts for _ in range(group_size)]
        sequences = []
        self.model.eval()
        for start in range(0,len(rows),self.max_batch):
            items = rows[start:start+self.max_batch]
            width = max(map(len,items))
            ids = torch.tensor([[self.pad]*(width-len(x))+x for x in items],device=dev)
            attention = torch.tensor([[0]*(width-len(x))+[1]*len(x) for x in items],device=dev)
            with torch.inference_mode():
                generated = self.model.generate(input_ids=ids,attention_mask=attention,do_sample=True,
                    top_p=1.,top_k=0,temperature=TEMPERATURE,max_new_tokens=cap,min_new_tokens=0,
                    pad_token_id=self.pad,use_cache=True)
            for tokens in generated[:,width:].cpu().tolist():
                cutoff = next((i for i,v in enumerate(tokens) if v in self.eos),None)
                sequences.append((tokens[:cutoff+1] if cutoff is not None else tokens,
                                  'stop' if cutoff is not None else 'length',None))
        return [sequences[i:i+group_size] for i in range(0,len(rows),group_size)]


class PolicyTrainer:
    def __init__(self,torch,model,first,kl_beta=KL_BETA,checkpoint_cached_tail=False):
        self.torch,self.model,self.first = torch,model,first
        self.kl_beta = kl_beta
        self.checkpoint_cached_tail = checkpoint_cached_tail
        self.base = model.get_base_model()
        self.body = self.base.model
        self.head = self.base.get_output_embeddings()
        self.device = model.device
        from torch.utils.checkpoint import checkpoint
        self.checkpoint = checkpoint

    def full_hidden(self,ids):
        return self.body(input_ids=ids,use_cache=False).last_hidden_state

    def tail_hidden(self,ticket,ids):
        if ticket.cache is None:
            return self.full_hidden(ids)
        h,kwargs = ticket.cache
        checkpoint = self.checkpoint if self.checkpoint_cached_tail and self.torch.is_grad_enabled() else None
        return consume_tail(self.body,self.first,h.to(self.device),
                            {k:transfer(v,self.device) for k,v in kwargs.items()},checkpoint=checkpoint)

    def sequence(self,ticket):
        full = ticket.prompt+ticket.tokens
        ids = self.torch.tensor([full[:-1]],device=self.device,dtype=self.torch.long)
        targets = self.torch.tensor(ticket.tokens,device=self.device,dtype=self.torch.long)
        return ids,targets,len(ticket.prompt)-1

    def prepare(self,ticket):
        torch = self.torch
        ids,targets,start = self.sequence(ticket)
        self.model.eval()
        handle = None
        if self.first is not None:
            def capture(_module,inp,kwargs):
                if len(inp)!=1 or kwargs['use_cache'] or kwargs.get('past_key_value') is not None:
                    raise RuntimeError('The training cache expects an unpadded native decoder call')
                ticket.cache = (transfer(inp[0],'cpu'),{k:transfer(v,'cpu') for k,v in kwargs.items()})
            handle = self.body.layers[self.first].register_forward_pre_hook(capture,with_kwargs=True)
        try:
            with torch.no_grad(),self.model.disable_adapter():
                ticket.reference = self.full_hidden(ids)[0,start:].detach().to('cpu',copy=True)
        finally:
            if handle is not None:
                handle.remove()
        with torch.no_grad():
            states = self.tail_hidden(ticket,ids)[0,start:]
            scores = []
            for offset in range(0,len(targets),LM_ROWS):
                sl = slice(offset,offset+LM_ROWS)
                logits = self.head(states[sl]).float()/TEMPERATURE
                scores.append(torch.log_softmax(logits,dim=-1).gather(1,targets[sl,None])[:,0])
            recomputed = torch.cat(scores).detach().cpu()
        if ticket.behavior_old is None:
            ticket.old = recomputed
            return 0.,0
        measured = torch.tensor(ticket.behavior_old,dtype=torch.float32)
        if measured.shape!=recomputed.shape or not torch.isfinite(measured).all():
            raise RuntimeError('Online behavior likelihoods are malformed')
        ticket.old = measured
        drift = float((measured-recomputed).abs().mean())
        return drift,len(targets)

    def accumulate(self,ticket,weight):
        torch = self.torch
        ids,targets,start = self.sequence(ticket)
        states = self.tail_hidden(ticket,ids)[0,start:]
        reference = ticket.reference.to(self.device)
        old = ticket.old.to(self.device)

        def segment(a,b,labels,replay_old):
            with torch.no_grad():
                frozen = self.head(b)
            pg,kl,clip,drift = exact_grpo_terms(torch,self.head(a),frozen,labels,replay_old,ticket.advantage)
            return ((pg+self.kl_beta*kl).sum(),pg.detach().sum(),kl.detach().sum(),
                    clip.sum(),drift.detach().sum())

        sums = []
        for offset in range(0,len(targets),LM_ROWS):
            sl = slice(offset,offset+LM_ROWS)
            args = (states[sl],reference[sl],targets[sl],old[sl])
            sums.append(self.checkpoint(segment,*args,use_reentrant=False))
        objective = torch.stack([v[0] for v in sums]).sum()/len(targets)
        (objective*weight).backward()
        return [float(torch.stack([v[k] for v in sums]).sum())/len(targets) for k in range(1,5)]

    def policy_kl(self,ticket):
        torch = self.torch
        ids,targets,start = self.sequence(ticket)
        with torch.no_grad():
            states = self.tail_hidden(ticket,ids)[0,start:]
            reference = ticket.reference.to(self.device)
            total = torch.zeros((),device=self.device)
            for offset in range(0,len(targets),LM_ROWS):
                sl = slice(offset,offset+LM_ROWS)
                lp = torch.log_softmax(self.head(states[sl]).float()/TEMPERATURE,dim=-1)
                lq = torch.log_softmax(self.head(reference[sl]).float()/TEMPERATURE,dim=-1)
                total += (lp.exp()*(lp-lq)).sum()
        return float(total)/len(targets)


def export(torch,model,path):
    target = path/'checkpoints/peft'
    model.save_pretrained(target,safe_serialization=True)
    return {str(p.relative_to(path)):digest(p) for p in target.iterdir() if p.is_file()}


def save_mid_checkpoint(torch,model,path,step,train_state):
    target = path/'checkpoints'/f'step_{step:03d}'
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(prefix='.midpoint-',dir=target.parent) as temp:
        staged = Path(temp)/'checkpoint'
        staged.mkdir()
        model.save_pretrained(staged/'peft',safe_serialization=True)
        torch.save(train_state,staged/'training_state.pt')
        manifest = {'step':step,'contract_sha256':digest(path/'contract.json'),
                    'step_receipt_sha256':digest(path/f'step_{step:03d}.json'),
                    'files_sha256':{str(p.relative_to(staged)):digest(p)
                                    for p in sorted(staged.rglob('*')) if p.is_file()}}
        atomic_json(staged/'manifest.json',manifest)
        staged.rename(target)
    return target


def seal_step_receipts(path,receipts):
    names = [f'step_{receipt["step"]:03d}.json' for receipt in receipts]
    return {name:digest(path/name) for name in names}


def run(args):
    if (not math.isfinite(args.kl_beta) or args.kl_beta<0 or args.update_epochs<1 or
            (args.max_policy_kl is not None and not 0<args.max_policy_kl<math.inf)):
        raise ValueError('Expected nonnegative KL beta, positive reuse count and a finite positive KL limit')
    if args.mid_checkpoint_step is not None and not 0<args.mid_checkpoint_step<args.steps:
        raise ValueError('The midpoint checkpoint must precede the terminal rollout step')
    if args.checkpoint_cached_tail and args.arm=='full':
        raise ValueError('The full arm already checkpoints its native blocks')
    if args.gradient_spectrum_only and (args.arm!='full' or args.steps!=1 or args.smoke_question or
                                         args.mid_checkpoint_step is not None or args.rollout_backend!='live'):
        raise ValueError('A gradient spectrum uses the first scheduled full-depth live rollout batch only')
    if args.save_gradient_reference and not args.gradient_spectrum_only:
        raise ValueError('Only a full-depth zero-update diagnostic may export reference gradients')
    if args.arm=='top8' and not (args.layer_spectrum and args.first_gradient_reference and args.checkpoint_cached_tail):
        raise ValueError('Sparse pilot requires a spectrum, aligned full-gradient reference and rematerialization')
    if args.arm!='top8' and (args.layer_spectrum or args.first_gradient_reference):
        raise ValueError('Sparse selection is reserved for top8')
    if digest(args.manifest)!=args.sha256:
        raise ValueError('Frozen support manifest hash mismatch')
    reward = reward_plugin(args.reward_module)
    if callable(getattr(reward,'load_panel',None)):
        rows = reward.load_panel(args.manifest,args.sha256,args.task,group='support')
        eligible_manifest({'support':rows},args.num_support)
    else:
        rows = eligible_manifest(read_json(args.manifest),args.num_support)
    if callable(getattr(reward,'build_reward',None)):
        grade = reward.build_reward(args.task,archive=args.archive,official=args.official)
    else:
        grade = lambda text,row,_finish:reward.reward(text,row)
    torch,peft,transformers = verify_environment(args)
    if args.preflight:
        return
    if (os.environ.get('CUDA_VISIBLE_DEVICES')!=args.gpu_uuid or torch.cuda.device_count()!=1 or
            f'GPU-{torch.cuda.get_device_properties(0).uuid}'!=args.gpu_uuid):
        raise RuntimeError('Expected the cooperative single-GPU lease')
    out = args.out
    out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists() or (out/'step_001.json').exists():
        raise ValueError('Output path already contains a training run')
    started = perf_counter()
    torch.manual_seed(args.seed)
    base = transformers.AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,
                     device_map={'':'cuda:0'},attn_implementation='sdpa',local_files_only=True).eval()
    base.requires_grad_(False)
    layer_count=base.config.num_hidden_layers
    config_sha=digest(args.model/'config.json')
    reference_scope={'task':args.task,'support_sha256':args.sha256,'model_config_sha256':config_sha,
                     'support_per_step':args.support_per_step,'seed':args.seed,'cap':args.cap,
                     'rollout_batch_seqs':args.rollout_batch_seqs,'beta':args.kl_beta}
    captured_energy=None
    if args.arm=='top8':
        spectrum=read_json(args.layer_spectrum)
        source=read_json(args.layer_spectrum.with_name('contract.json'))
        signed=read_json(args.layer_spectrum.with_name('summary.json'))
        if (len(spectrum['layers'])!=layer_count or spectrum['task']!=args.task
                or spectrum['optimizer_updates']!=0 or not source['gradient_spectrum_only']
                or spectrum['initial_adapter_sha256']!=spectrum['final_adapter_sha256']
                or source['support_manifest_sha256']!=args.sha256 or source['model_config_sha256']!=config_sha
                or source['seed']!=args.seed or source['support_per_step']!=args.support_per_step
                or signed['contract_sha256']!=digest(args.layer_spectrum.with_name('contract.json'))
                or signed['gradient_spectrum_sha256']!=digest(args.layer_spectrum)):
            raise ValueError('Sparse selection requires the matching sealed zero-update spectrum')
        selected,captured_energy=choose_layers(spectrum)
        indices=list(selected)
    else:
        indices=layer_targets(args.arm,layer_count)
    cfg = peft.LoraConfig(r=RANK,lora_alpha=ALPHA,lora_dropout=0.,bias='none',target_modules=list(TARGETS),
                          task_type='CAUSAL_LM',layers_to_transform=indices,
                          layers_pattern=['layers'] if indices else None)
    model = peft.get_peft_model(base,cfg)
    if args.arm=='full':
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    all_layers = set(indices if indices else range(base.config.num_hidden_layers))
    injected = {n for n,m in model.get_base_model().named_modules() if hasattr(m,'lora_A')}
    expected = {(layer,module) for layer in all_layers for module in TARGETS}
    pattern = re.compile(r'model\.layers\.(\d+)\.(?:self_attn|mlp)\.([a-z_]+)')
    located = {(int(match[1]),match[2]) for n in injected if (match:=pattern.fullmatch(n))}
    train = {n:p for n,p in model.named_parameters() if p.requires_grad}
    if len(injected)!=len(expected) or located!=expected or any('lora_' not in n for n in train):
        raise ValueError('PEFT trainable policy changed layer scope or target projections')
    reference = load_gradient_reference(args.first_gradient_reference,train,reference_scope) if args.first_gradient_reference else None
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    prompts = [prepare_prompt(tokenizer,reward,row) for row in rows]
    plan = (smoke_plan(rows,args.smoke_question,args.steps,args.support_per_step) if args.smoke_question else
            optimizer_plan(len(rows),args.steps,args.support_per_step,args.seed))
    if args.rollout_backend=='live':
        from turn40_rollout import CurrentPolicyRollout
        rollout = CurrentPolicyRollout(model,temperature=TEMPERATURE,max_sequences=args.rollout_batch_seqs)
        sample = getattr(rollout,'groups',None)
        if sample is None:
            sample = lambda x,seed,g,cap:[rollout(p,seed+i,g,cap) for i,p in enumerate(x)]
    else:
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        sample = HFPolicyRollout(torch,model,pad,args.rollout_batch_seqs).groups
    teacher = PolicyTrainer(torch,model,min(indices) if indices else None,kl_beta=args.kl_beta,
                            checkpoint_cached_tail=args.checkpoint_cached_tail)
    params = list(train.values())
    optim = None if args.gradient_spectrum_only else torch.optim.AdamW(params,lr=args.lr)
    initial_sha = parameter_sha256(torch,train) if args.gradient_spectrum_only else None
    contract = {'task':args.task,'arm':args.arm,'rank':RANK,'alpha':ALPHA,'target_modules':list(TARGETS),
                'layers':sorted(all_layers),'trainable_tensors':len(train),'trainable_params':sum(p.numel() for p in params),
                'group_size':GROUP_SIZE,'temperature':TEMPERATURE,'top_p':1.,'top_k':0,
                'clip_epsilon':CLIP,'advantage_epsilon':ADV_EPS,'kl_beta':args.kl_beta,
                'kl_direction':'exact full-vocabulary KL(current||adapter-disabled native base), both T=.8',
                'max_policy_kl_nats':args.max_policy_kl,
                'importance_policy':'same native current policy and stored old-policy chosen-token log probs at T=.8',
                'ticket_loss':'per-completion token mean, then equal per ticket and equal per question',
                'full_gradient_checkpointing':args.arm=='full',
                'tail_gradient_checkpointing':args.checkpoint_cached_tail,
                'cap_reward_zero':True,'cap_new_tokens':args.cap,'steps':args.steps,'micro_reuse_updates':args.update_epochs,
                'mid_checkpoint_step':args.mid_checkpoint_step,
                'gradient_spectrum_only':args.gradient_spectrum_only,
                'support_per_step':args.support_per_step,'support_count':len(rows),'support_exposure':len(set(sum(plan,[]))),
                'named_smoke_questions':args.smoke_question,
                'support_manifest_sha256':args.sha256,'reward_module_sha256':digest(args.reward_module),
                'model_config_sha256':digest(args.model/'config.json'),'peft_commit':PEFT_COMMIT,'gpu_uuid':args.gpu_uuid,
                'seed':args.seed,'lr':args.lr,'rollout_backend':args.rollout_backend,'setup_s':perf_counter()-started}
    if args.arm=='top8':
        contract.update(layer_spectrum_sha256=digest(args.layer_spectrum),captured_energy=captured_energy,
                        gradient_reference_sha256=reference[0]['weights_sha256'],frozen_prefix_blocks=min(indices),
                        actual_layer_count=layer_count)
    atomic_json(out/'contract.json',contract)
    receipts = []
    stopped = False
    peak_kl = 0.
    midpoint = None
    terminal_state = None
    parity = None
    for i,ix in enumerate(plan,1):
        begin = perf_counter()
        atomic_json(out/'progress.json',{'status':'ROLLOUT','step':i,'total':len(plan),'ended_steps':i-1})
        torch.cuda.reset_peak_memory_stats()
        sampled = sample([prompts[q] for q in ix],args.seed+100003*i,GROUP_SIZE,args.cap)
        if len(sampled)!=len(ix) or any(len(g)!=GROUP_SIZE for g in sampled):
            raise RuntimeError('The native rollout broke grouped ticket cardinality')
        rollout_s = perf_counter()-begin
        batch = []
        for q,gr in zip(ix,sampled):
            scores, group = [],[]
            for token_ids,reason,old in gr:
                if not token_ids or len(token_ids)>args.cap or reason not in {'stop','length'}:
                    raise RuntimeError('Invalid native rollout ticket')
                text = tokenizer.decode(token_ids,skip_special_tokens=True)
                scored = 0. if reason=='length' else float(grade(text,rows[q],reason))
                if not math.isfinite(scored) or not 0<=scored<=1:
                    raise ValueError('Expected a finite unit-interval task reward')
                scores.append(scored)
                group.append(Ticket(prompts[q],token_ids,reason,scored,behavior_old=old))
            for ticket,adv in zip(group,group_advantages(scores)):
                ticket.advantage = adv
            batch.append(group)
        tickets = [t for group in batch for t in group]
        questions=[rows[q].get('source_row_id',rows[q].get('id',rows[q].get('q'))) for q in ix]
        if reference is not None and i==1 and batch_sha(questions,tickets)!=reference[0]['batch_sha256']:
            raise RuntimeError('Sparse parity must replay identical on-policy initial prompts, tokens and rewards')
        atomic_json(out/'progress.json',{'status':'FREEZE_OLD_AND_REFERENCE','step':i,'total':len(plan),'ended_steps':i-1})
        reference_begin = perf_counter()
        old_checks = [teacher.prepare(t) for t in tickets]
        reference_s = perf_counter()-reference_begin
        if args.gradient_spectrum_only:
            atomic_json(out/'progress.json',{'status':'MEASURE_FIRST_BATCH_GRADIENT','step':1,'total':1,'ended_steps':0})
            model.train()
            gradient_start = perf_counter()
            parts = [teacher.accumulate(t,1/len(tickets)) for t in tickets]
            observations = [(key,float(torch.linalg.vector_norm(value.grad.detach().float()))**2)
                            for key,value in train.items() if value.grad is not None]
            stats = gradient_energy(observations,base.config.num_hidden_layers)
            gradient_s = perf_counter()-gradient_start
            after_sha = parameter_sha256(torch,train)
            if initial_sha!=after_sha:
                raise RuntimeError('The diagnostic modified trainable weight bytes')
            rewards = [t.reward for t in tickets]
            stats.update(task=args.task,diagnostic='first_batch_gradient_spectrum',optimizer_updates=0,
                         questions=[rows[q].get('source_row_id',rows[q].get('id',rows[q].get('q'))) for q in ix],
                         group_size=GROUP_SIZE,rewards=rewards,mixed_groups=sum(len({t.reward for t in g})>1 for g in batch),
                         completion_tokens=sum(len(t.tokens) for t in tickets),
                         cap_count=sum(t.finish_reason=='length' for t in tickets),
                         old_live_values_checked=sum(n for _,n in old_checks),
                         initial_adapter_sha256=initial_sha,final_adapter_sha256=after_sha,
                         policy_to_reference_kl_nats=sum(p[1] for p in parts)/len(parts),
                         timing={'rollout_s':rollout_s,'reference_s':reference_s,'gradient_s':gradient_s,
                                 'allocated_gpu_s':perf_counter()-started},memory=gpu_peak(torch))
            if args.save_rollouts:
                stats['samples']=[{'completion':t.tokens,'finish_reason':t.finish_reason,'advantage':t.advantage} for t in tickets]
            atomic_json(out/'gradient_spectrum.json',stats)
            if args.save_gradient_reference:
                save_gradient_reference(out,train,reference_scope,batch_sha(questions,tickets))
            atomic_json(out/'summary.json',{'status':'COMPLETE','task':args.task,'diagnostic':'first_batch_gradient_spectrum',
                         'optimizer_updates':0,'rollouts':len(tickets),'support_manifest_sha256':args.sha256,
                         'contract_sha256':digest(out/'contract.json'),
                         'gradient_spectrum_sha256':digest(out/'gradient_spectrum.json')})
            atomic_json(out/'progress.json',{'status':'COMPLETE','ended_steps':1})
            print(f'First-batch gradient spectrum: {len(tickets)} draws, {gradient_s:.2f}s backward, 0 optimizer updates',flush=True)
            return
        atomic_json(out/'progress.json',{'status':'OPTIMIZE','step':i,'total':len(plan),'ended_steps':i-1})
        updates = []
        for inner in range(1,args.update_epochs+1):
            update_start = perf_counter()
            model.train()
            optim.zero_grad(set_to_none=True)
            parts = [teacher.accumulate(t,1/len(tickets)) for t in tickets]
            if reference is not None and i==inner==1:
                parity=gradient_parity(train,reference[1])
                atomic_json(out/'first_step_gradient_parity.json',parity | {'batch_sha256':reference[0]['batch_sha256'],
                            'reference_sha256':reference[0]['weights_sha256'],'selected_layers':indices})
                reference=None
                if not parity['passed']:
                    raise RuntimeError('Sparse first-step gradients exceeded the declared BF16 parity tolerance')
            means = [sum(x)/len(tickets) for x in zip(*parts)]
            peak_kl = max(peak_kl,means[1])
            if policy_kl_stops(means[1],args.max_policy_kl):
                stopped = True
                break
            grad = float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
            optim.step()
            updates.append(dict(zip(('pg_loss','kl_behavior_nats','clipped_token_fraction','absolute_old_logprob_shift'),means))
                           |{'inner_update':inner,'grad_norm':grad,'update_s':perf_counter()-update_start,
                             'kl_current_to_reference_nats':means[1]})
        optim.zero_grad(set_to_none=True)
        post_kl = None
        kl_audit_s = 0.
        if args.max_policy_kl is not None and not stopped:
            kl_start = perf_counter()
            model.eval()
            post_kl = sum(teacher.policy_kl(t) for t in tickets)/len(tickets)
            kl_audit_s = perf_counter()-kl_start
            peak_kl = max(peak_kl,post_kl)
            stopped = policy_kl_stops(post_kl,args.max_policy_kl)
        torch.cuda.synchronize()
        receipt = {'step':i,'questions':[rows[q].get('source_row_id',rows[q].get('id',rows[q].get('q'))) for q in ix],
                   'completion_tokens':sum(len(t.tokens) for t in tickets),
                   'rewards':[t.reward for t in tickets],'mean_reward':sum(t.reward for t in tickets)/len(tickets),
                   'cap_count':sum(t.finish_reason=='length' for t in tickets),
                   'mixed_group_count':sum(len({t.reward for t in gr})>1 for gr in batch),
                   'old_live_check_ticket_mean_abs_lprobs':sum(v for v,n in old_checks)/len(tickets),
                   'old_live_values_checked':sum(n for v,n in old_checks),'rollout_s':rollout_s,'reference_s':reference_s,
                   'updates':updates,'wall_s':perf_counter()-begin,'memory':gpu_peak(torch),
                   'post_update_kl_nats':post_kl if post_kl is not None and math.isfinite(post_kl) else None,
                   'policy_kl_audit_s':kl_audit_s}
        if stopped:
            breach = means[1] if post_kl is None else post_kl
            receipt['kl_breach'] = {'nats':breach if math.isfinite(breach) else None,
                                    'finite':math.isfinite(breach),'limit':args.max_policy_kl,
                                    'phase':'before_update' if post_kl is None else 'after_update'}
        if args.save_rollouts:
            receipt['samples'] = [{'completion':t.tokens,'finish_reason':t.finish_reason,'advantage':t.advantage} for t in tickets]
        atomic_json(out/f'step_{i:03d}.json',receipt)
        receipts.append({k:v for k,v in receipt.items() if k!='samples'})
        print(f'step {i}/{len(plan)}: reward={receipt["mean_reward"]:.4f} tok={receipt["completion_tokens"]} '
              f'cap={receipt["cap_count"]} post_kl={post_kl} wall={receipt["wall_s"]:.2f}s',flush=True)
        if stopped:
            print(f'Policy KL guard tripped: {receipt["kl_breach"]}',flush=True)
            break
        if i==args.mid_checkpoint_step or (args.save_terminal_state and i==len(plan)):
            checkpoint_started = perf_counter()
            target = save_mid_checkpoint(torch,model,out,i,{
                'step':i,'optimizer_updates':sum(len(r['updates']) for r in receipts),
                'optimizer':optim.state_dict(),'torch_rng':torch.get_rng_state(),
                'cuda_rng':torch.cuda.get_rng_state(), 'python_rng':random.getstate()})
            state = {'step':i,'path':str(target.relative_to(out)),
                     'manifest_sha256':digest(target/'manifest.json'),
                     'allocated_gpu_s':perf_counter()-checkpoint_started}
            if i==len(plan):
                terminal_state=state
            else:
                midpoint=state
            print(f'Saved resumable checkpoint: {state}',flush=True)
    ckpt = {} if stopped else export(torch,model,out)
    elapsed = perf_counter()-started
    status = 'EARLY_STOP_KL_LIMIT' if stopped else 'COMPLETE'
    result = {'status':status,'contract_sha256':digest(out/'contract.json'),'rollout_steps':len(receipts),
              'optimizer_updates':sum(len(r['updates']) for r in receipts),'rollouts':len(receipts)*args.support_per_step*GROUP_SIZE,
              'peak_policy_kl_nats':peak_kl if math.isfinite(peak_kl) else None,
              'terminal_batch_policy_kl_nats':post_kl if post_kl is not None and math.isfinite(post_kl) else None,
              'completion_tokens':sum(x['completion_tokens'] for x in receipts),'timing':{'wall_s':elapsed,
              'allocated_gpu_h':elapsed/3600,'rollout_s':sum(x['rollout_s'] for x in receipts),
              'reference_s':sum(x['reference_s'] for x in receipts),
              'policy_kl_audit_s':sum(x['policy_kl_audit_s'] for x in receipts),
              'optimizer_s':sum(u['update_s'] for x in receipts for u in x['updates'])},
              'checkpoint':str(out/'checkpoints/peft') if ckpt else None,'checkpoint_sha256':ckpt,
              'mid_checkpoint':midpoint,'terminal_state':terminal_state,
              'first_step_gradient_parity':parity,
              'receipt_sha256':seal_step_receipts(out,receipts)}
    atomic_json(out/'summary.json',result)
    atomic_json(out/'progress.json',{'status':status,'ended_steps':len(receipts)})


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','reward-module','model','out','peft-source','peft-receipt'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--archive',type=Path)
    parser.add_argument('--official',type=Path)
    parser.add_argument('--sha256',required=True)
    parser.add_argument('--expected-model-sha')
    parser.add_argument('--gpu-uuid',required=True)
    parser.add_argument('--task',choices=('math','countdown','gsm8k'),required=True)
    parser.add_argument('--arm',choices=(*TAIL_DEPTHS,'full','top8'),required=True)
    parser.add_argument('--steps',type=int,default=30)
    parser.add_argument('--support-per-step',type=int,default=8)
    parser.add_argument('--num-support',type=int,default=120)
    parser.add_argument('--seed',type=int,default=40126)
    parser.add_argument('--cap',type=int,default=2048)
    parser.add_argument('--lr',type=float,default=3e-5)
    parser.add_argument('--kl-beta',type=float,default=KL_BETA)
    parser.add_argument('--max-policy-kl',type=float)
    parser.add_argument('--mid-checkpoint-step',type=int)
    parser.add_argument('--gradient-spectrum-only',action='store_true')
    parser.add_argument('--save-gradient-reference',action='store_true')
    parser.add_argument('--layer-spectrum',type=Path)
    parser.add_argument('--first-gradient-reference',type=Path)
    parser.add_argument('--save-terminal-state',action='store_true')
    parser.add_argument('--checkpoint-cached-tail',action='store_true')
    parser.add_argument('--rollout-batch-seqs',type=int,default=32)
    parser.add_argument('--update-epochs',type=int,default=1)
    parser.add_argument('--rollout-backend',choices=('hf','live'),default='live')
    parser.add_argument('--save-rollouts',action='store_true')
    parser.add_argument('--smoke-question',action='append',default=[])
    parser.add_argument('--preflight',action='store_true')
    run(parser.parse_args())


if __name__=='__main__':
    cli()
