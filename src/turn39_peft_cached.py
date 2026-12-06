#!/usr/bin/env python3
"""Cache native BF16 Qwen decoder inputs and fit Last2/Last4-only official PEFT."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from time import perf_counter

from formal_discovery import atomic_json, digest, read_json
from turn37_peft_dpo import ALPHA, LORA_TARGETS, MODEL_CONFIG, PEFT_COMMIT, RANK, gpu_peak, verify_environment
from turn38_peft_depth import (AUDIT_SHA, BETA_EFF, HORIZON_Q_PER_STEP, KL_LIMIT, LR, SEED,
                               MeanObjective, epoch_fit, evaluate, export_factors, policy_kl, reference,
                               summarize_bank, support_protocol)
from turn39_peft_full_scale import TARGET

GPU = 'GPU-12f867e4-0321-d796-ac8d-d5e97883d1f0'
ARMS = ('last2_cached','last4_cached')
GRID = (.25,.375,.5,.75,1.,1.25,1.5,2.,3.,4.)
RAW_PASSES = 2


def tail_indices(arm):
    return {'last2_cached':(26,27),'last4_cached':(24,25,26,27)}[arm]


def cache_inputs(full,bank):
    keys = {tuple(prompt+tokens[:-1]) for prompt,tickets,_ in full.values() for tokens in tickets.values()}
    keys.update(tuple(prompt+tokens[:max(pos)]) for _,_,pos,prompt,tokens in bank)
    return sorted(keys,key=lambda ids:(len(ids),ids))


def narrow_scale(results):
    options = {k:v for k,v in results.items() if 0<=v<=KL_LIMIT and math.isfinite(v)}
    if not options:
        return None
    lo,hi = TARGET
    return min(options,key=lambda s:(max(lo-options[s],options[s]-hi,0.),abs(math.log(s)),s))


def transfer(value,device):
    if isinstance(value,tuple):
        return tuple(transfer(x,device) for x in value)
    return value.detach().to(device=device,copy=True) if hasattr(value,'detach') else value


def consume_tail(body,first,states,kwargs,*,checkpoint=None):
    for layer in body.layers[first:]:
        output = (layer(states,**kwargs) if checkpoint is None else
                  checkpoint(layer,states,use_reentrant=False,**kwargs))
        states = output[0]
    return body.norm(states)


class CachedObjective(MeanObjective):
    def __init__(self,torch,model,device,start,cache):
        super().__init__(torch,model,device,{})
        self.first,self.cache = start,cache

    def hidden(self,tokens):
        states,kwargs = self.cache[tuple(tokens)]
        local = {key:transfer(value,self.device) for key,value in kwargs.items()}
        states = states.to(self.device)
        if states.requires_grad or states.grad_fn is not None:
            raise RuntimeError('Cached frozen lower-layer input must be detached from its computation graph')
        return consume_tail(self.base.model,self.first,states,local)[0]


def capture_cache(torch,qwen,device,inputs,out):
    if not inputs:
        raise ValueError('Cannot capture an empty matched support training bank')
    body = qwen.model
    qwen.eval()
    caches = {24:{},26:{}}
    hashes = {i:hashlib.sha256() for i in caches}
    counts = {i:{'state_bytes':0,'position_bytes':0,'causal_mask_none':0} for i in caches}
    pending = {}

    def listener(i):
        def hook(_module,args,kwargs):
            if (len(args)!=1 or kwargs['use_cache'] or kwargs['past_key_value'] is not None
                    or kwargs['output_attentions'] or not isinstance(kwargs['position_embeddings'],tuple)):
                raise ValueError('Unexpected native Qwen decoder call for the cache')
            position = kwargs['position_ids']
            if not torch.equal(position,kwargs['cache_position'].unsqueeze(0)):
                raise ValueError('The isolated completion cache expects native unpadded token positions')
            pending[i] = (transfer(args[0],'cpu'),{key:transfer(value,'cpu') for key,value in kwargs.items()})
        return hook

    began = perf_counter()
    handles = [body.layers[i].register_forward_pre_hook(listener(i),with_kwargs=True) for i in caches]
    examples = {0,len(inputs)//3,2*len(inputs)//3,len(inputs)-1}
    verified = []
    try:
        with torch.no_grad():
            for index,tokens in enumerate(inputs):
                pending.clear()
                native = body(input_ids=torch.tensor([tokens],device=device),use_cache=False).last_hidden_state
                if pending.keys()!=caches.keys():
                    raise RuntimeError('Frozen prefix capture omitted a requested depth')
                for i,(h,kwargs) in pending.items():
                    if h.dtype!=torch.bfloat16 or h.shape[:2]!=(1,len(tokens)) or h.requires_grad:
                        raise ValueError('Cached tensor changed native dtype, length or detachment')
                    caches[i][tokens] = (h,kwargs)
                    checksum = hashes[i]
                    checksum.update(json.dumps(tokens,separators=(',',':')).encode())
                    checksum.update(h.contiguous().view(torch.uint8).numpy())
                    counts[i]['state_bytes'] += h.numel()*h.element_size()
                    counts[i]['causal_mask_none'] += int(kwargs['attention_mask'] is None)
                    for name,values in kwargs.items():
                        checksum.update(name.encode())
                        for value in (values if isinstance(values,tuple) else (values,)):
                            if hasattr(value,'detach'):
                                checksum.update(value.contiguous().view(torch.uint8).numpy())
                                counts[i]['position_bytes'] += value.numel()*value.element_size()
                            else:
                                checksum.update(repr(value).encode())
    finally:
        for handle in handles:
            handle.remove()
    # No hooks are left installed while validating or fitting the tail.
    with torch.no_grad():
        for index in sorted(examples):
            tokens = inputs[index]
            native = body(input_ids=torch.tensor([tokens],device=device),use_cache=False).last_hidden_state
            check = {'seq_len':len(tokens),'depths':{}}
            for i in caches:
                h,kw = caches[i][tokens]
                replay = consume_tail(body,i,h.to(device),{k:transfer(v,device) for k,v in kw.items()})
                err = float((replay.float()-native.float()).abs().max().item())
                if not torch.equal(replay,native):
                    raise ArithmeticError(f'Native/cached tail forward changed at layer {i}: {err}')
                probe = torch.tensor((0,len(tokens)-1),device=device)
                head = qwen.get_output_embeddings()
                if not torch.equal(head(replay[:,probe]),head(native[:,probe])):
                    raise ArithmeticError('Native and cached tail agreed in hidden state, but not logits')
                check['depths'][str(i)] = {'exact_last_hidden':True,'exact_first_and_last_logits':True}
            verified.append(check)
    torch.cuda.synchronize()
    elapsed = perf_counter()-began
    summary = {'status':'COMPLETE','unique_inputs':len(inputs),'prefix_forward_tokens':sum(map(len,inputs)),
        'wall_s':elapsed,'shared_cache_gpu_h':elapsed/3600,'native_full_equals_tail':verified,
        'depths':{str(i):counts[i]|{'capture_sha256':hashes[i].hexdigest()} for i in caches}}
    atomic_json(out/'shared_cache.json',summary)
    return caches,summary


def set_scale(model,scale):
    for module in model.get_base_model().modules():
        if hasattr(module,'lora_A'):
            module.set_scale('default',scale)


def adjust_config(path,scale):
    cfg = read_json(path)
    if cfg.get('alpha_pattern') or cfg.get('use_rslora') or not (ALPHA*scale).is_integer():
        raise ValueError('Expected exactly representable uniform official LoRA scale')
    atomic_json(path,cfg|{'lora_alpha':int(ALPHA*scale)})


def run_arm(torch,peft,qwen,device,arm,cache,shared,fit,cal,bank,args):
    out = args.out/arm
    out.mkdir(parents=True,exist_ok=True)
    indices = tail_indices(arm)
    torch.manual_seed(SEED)
    qwen.requires_grad_(False)
    config = peft.LoraConfig(r=RANK,lora_alpha=ALPHA,lora_dropout=0.,bias='none',target_modules=list(LORA_TARGETS),
                      task_type='CAUSAL_LM',layers_to_transform=list(indices),layers_pattern=['layers'])
    model = peft.get_peft_model(qwen,config)
    names = {n for n,m in model.get_base_model().named_modules() if hasattr(m,'lora_A')}
    expected = {f'model.layers.{i}.self_attn.{target}' for i in indices for target in LORA_TARGETS}
    if names!=expected or any(p.requires_grad and 'lora_' not in n for n,p in model.named_parameters()):
        raise ValueError('The official PEFT configuration changed the last-block-only training scope')
    obj = CachedObjective(torch,model,device,indices[0],cache)
    params = [p for p in model.parameters() if p.requires_grad]
    initial = {k:v.detach().cpu().clone() for k,v in peft.get_peft_model_state_dict(model).items()}
    full = fit|cal
    started = perf_counter()
    refs,bases = reference(obj,model,full,bank,out)
    ref_wall = perf_counter()-started
    nsteps = math.ceil(len(fit)/HORIZON_Q_PER_STEP)
    contract = {'arm':arm,'layers':list(indices),'targets':sorted(names),'rank':RANK,'alpha_init':ALPHA,
        'training_lr':LR,'beta_eff':BETA_EFF,'objective':'Turn38 paired mean-completion DPO, no explicit KL penalty',
        'fit':summarize_bank(fit),'calibration':summarize_bank(cal),'refit':summarize_bank(full),
        'support_bank_sha256':args.bank_sha256,'audit_plan_sha256':AUDIT_SHA,'shared_cache_sha256':digest(args.out/'shared_cache.json'),
        'lora_only':True,'no_lower_layer_train_forward_or_backward':True,'heldout_used':False,'peft_commit':PEFT_COMMIT,
        'pilot_grid':list(GRID),'kl_target_nats':list(TARGET),'kl_ceiling_nats':KL_LIMIT,'gpu_uuid':GPU}
    atomic_json(out/'contract.json',contract)
    opt = torch.optim.AdamW(params,lr=LR)
    pilot = []
    best_state,best_row = None,None
    for epoch in range(1,RAW_PASSES+1):
        atomic_json(out/'progress.json',{'status':'PILOT','epoch':epoch})
        t = perf_counter()
        torch.cuda.reset_peak_memory_stats()
        row = epoch_fit(obj,model,fit,refs,opt,nsteps,params,epoch)
        training_wall = perf_counter()-t
        native = evaluate(obj,model,cal,refs,bank,bases)
        records = {1.:native['kl']}
        if not TARGET[0]<=native['kl']['mean_nats']<=TARGET[1]:
            for scale in GRID:
                if scale!=1.:
                    set_scale(model,scale)
                    records[scale] = policy_kl(obj,bank,bases)
        chosen = narrow_scale({k:v['mean_nats'] for k,v in records.items()})
        set_scale(model,1.)
        record = row|{'epoch':epoch,'native':native,'scale_metrics':{str(k):v for k,v in records.items()},
          'chosen_scale':chosen,'selected_kl':records[chosen]['mean_nats'] if chosen else None,
          'train_wall_s':training_wall,'total_wall_s':perf_counter()-t,'memory':gpu_peak(torch)}
        pilot.append(record)
        atomic_json(out/'pilot.json',pilot)
        if chosen is not None:
            quality = lambda r:(max(TARGET[0]-r['selected_kl'],r['selected_kl']-TARGET[1],0.),
                                r['native']['question_equal_dpo_loss'],r['epoch'])
            if best_row is None or quality(record)<quality(best_row):
                best_row = record
                best_state = {k:v.detach().cpu().clone() for k,v in peft.get_peft_model_state_dict(model).items()}
        if best_row and TARGET[0]<=best_row['selected_kl']<=TARGET[1]:
            break
    if best_row is None:
        atomic_json(out/'summary.json',{'status':'BLOCKED_PILOT_KL','contract_sha256':digest(out/'contract.json'),
                                'pilot':pilot,'shared_cache_wall_s':shared['wall_s']})
        return model.unload()
    atomic_json(out/'choice.json',best_row)
    peft.set_peft_model_state_dict(model,best_state)
    pilot_files = export_factors(torch,model,{},out/'fit96_checkpoint')
    peft.set_peft_model_state_dict(model,initial)
    opt = torch.optim.AdamW(params,lr=LR)
    refit = []
    for epoch in range(1,best_row['epoch']+1):
        atomic_json(out/'progress.json',{'status':'FULL120_REFIT','epoch':epoch,'total':best_row['epoch']})
        t = perf_counter()
        torch.cuda.reset_peak_memory_stats()
        fitmetrics = epoch_fit(obj,model,full,refs,opt,nsteps,params,epoch)
        refit.append(fitmetrics|{'epoch':epoch,'wall_s':perf_counter()-t,'memory':gpu_peak(torch)})
    model.eval()
    native_final = policy_kl(obj,bank,bases)
    outputs = export_factors(torch,model,{},out/'checkpoints')
    scale = best_row['chosen_scale']
    set_scale(model,scale)
    audited = policy_kl(obj,bank,bases)
    matched = TARGET[0]<=audited['mean_nats']<=TARGET[1]
    export = out/'checkpoints'
    if scale!=1.:
        export = out/'matched_scale/checkpoints'
        export.mkdir(parents=True,exist_ok=True)
        export_factors(torch,model,{},export)
        adjust_config(export/'peft/adapter_config.json',scale)
    chosen_files = {str(p.relative_to(export)):digest(p) for p in export.rglob('*') if p.is_file()}
    torch.cuda.synchronize()
    wall = perf_counter()-started
    atomic_json(out/'summary.json',{'status':'COMPLETE','arm':arm,'pilot':pilot,'chosen':best_row,
        'contract_sha256':digest(out/'contract.json'),'full120_refit':refit,'unscaled_refit_kl':native_final,
        'scaled_refit_kl':audited,'chosen_in_target':matched,'within_hard_kl_ceiling':audited['mean_nats']<=KL_LIMIT,
        'scale_calibration_scope':'Scale frozen from saved fit96 on isolated cal24; audited again once after full120 refit.',
        'reference_wall_s':ref_wall,'shared_setup_and_cache_s':shared['wall_s'],'allocated_fit_and_audit_gpu_h':wall/3600,
        'pilot_training_wall_s':sum(x['train_wall_s'] for x in pilot),'refit_training_wall_s':sum(x['wall_s'] for x in refit),
        'checkpoint':str(export),'checkpoint_sha256':chosen_files,'fit96_checkpoint_sha256':pilot_files,
        'unscaled_checkpoint_sha256':outputs,'lora_numel':sum(p.numel() for p in params)})
    atomic_json(out/'progress.json',{'status':'COMPLETE'})
    return model.unload()


def run(args):
    from turn38_math_pairs import load_data

    if digest(args.bank)!=args.bank_sha256:
        raise ValueError('Turn39 requires the exact pre-frozen support-only bank')
    fit,cal,bank = support_protocol(load_data(args.bank)['questions'])
    torch,peft,transformers = verify_environment(args)
    if args.preflight:
        return
    if (os.environ.get('CUDA_VISIBLE_DEVICES')!=GPU or torch.cuda.device_count()!=1 or
            f'GPU-{torch.cuda.get_device_properties(0).uuid}'!=GPU):
        raise RuntimeError('Expected the cooperative GPU2 lease')
    args.out.mkdir(parents=True,exist_ok=True)
    started = perf_counter()
    device = torch.device('cuda:0')
    qwen = transformers.AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,
        attn_implementation='sdpa',device_map={'':str(device)},local_files_only=True).eval()
    if qwen.config.num_hidden_layers!=28 or qwen.config.attention_dropout!=0 or qwen.config.tie_word_embeddings:
        raise ValueError('The frozen Qwen cache requires dropout disabled and an independent vocabulary head')
    qwen.requires_grad_(False)
    qwen.config.use_cache = False
    init_s = perf_counter()-started
    atomic_json(args.out/'cached_progress.json',{'status':'NATIVE_CACHE_CAPTURE'})
    caches,shared = capture_cache(torch,qwen,device,cache_inputs(fit|cal,bank),args.out)
    for m in (qwen.model.embed_tokens,*qwen.model.layers[:24]):
        m.to('cpu')
    torch.cuda.empty_cache()
    for arm in ARMS:
        if not (args.out/arm/'summary.json').is_file():
            atomic_json(args.out/'cached_progress.json',{'status':'FIT','arm':arm})
            qwen = run_arm(torch,peft,qwen,device,arm,caches[tail_indices(arm)[0]],shared,fit,cal,bank,args)
    atomic_json(args.out/'cached_progress.json',{'status':'COMPLETE','shared_model_load_s':init_s,
        'shared_cache_sha256':digest(args.out/'shared_cache.json'),'total_one_gpu_wall_s':perf_counter()-started})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('bank','model','peft-source','peft-receipt','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--bank-sha256',required=True)
    cli.add_argument('--preflight',action='store_true')
    run(cli.parse_args())
