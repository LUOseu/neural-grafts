#!/usr/bin/env python3
"""Optional label-free Turn38 depth scaling on the reused support KL positions."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
from time import perf_counter

from formal_discovery import atomic_json, digest, read_json
from turn38_peft_depth import (AUDIT_POSITIONS, AUDIT_SHA, KL_LIMIT, KL_WINDOW, MeanObjective,
                               policy_kl, verify_environment)

SCALES = (.5,1.,1.5,2.)


def scale_choice(values, *, pilot=False):
    if any(s<=0 or not math.isfinite(v) or v<0 for s,v in values.items()):
        raise ValueError('Scale candidates require finite positive scales and finite non-negative measured KL')
    low,high = KL_WINDOW
    legal = {s:v for s,v in values.items() if v<=KL_LIMIT}
    if not legal:
        return None
    return min(legal,key=lambda s:(max(low-legal[s],legal[s]-high,0.),
                                 abs(legal[s]-(low+high)/2) if pilot else 0.,abs(math.log(s)),s))


def audit_bank(prepared):
    bank = []
    for row in prepared['questions']:
        if row['split']!='calibration':
            continue
        ticket = min(row['tickets'],key=lambda r:r['slot'])
        ids = ticket['token_ids']
        n = min(len(ids),AUDIT_POSITIONS)
        if not n:
            raise ValueError('Empty native KL trajectory')
        offsets = [0] if n==1 else [i*(len(ids)-1)//(n-1) for i in range(n)]
        bank.append((row['q'],ticket['slot'],offsets,row['prompt_token_ids'],ids))
    encoded = json.dumps([[q,slot,pos] for q,slot,pos,_,_ in bank],separators=(',',':')).encode()
    if hashlib.sha256(encoded).hexdigest()!=AUDIT_SHA or len(bank)!=24:
        raise ValueError('Turn38 common audit coordinate hash changed')
    return bank


def run(args):
    from turn38_math_pairs import load_data

    source = read_json(args.fit/'summary.json')
    contract = read_json(args.fit/'contract.json')
    if (source['status']!='COMPLETE' or digest(args.fit/'contract.json')!=source['contract_sha256']
            or digest(args.bank)!=contract['bank_sha256'] or contract['calibration_audit_plan_sha256']!=AUDIT_SHA):
        raise ValueError('Finalized unscaled depth fit and signed common support KL bank are required')
    for file,sha in source['checkpoint_sha256'].items():
        if digest(args.fit/file)!=sha:
            raise ValueError(f'Unscaled depth artifact changed: {file}')
    old_kl = source['final_support_kl']['mean_nats']
    original_artifact = {Path(file).relative_to('checkpoints').as_posix():sha
                         for file,sha in source['checkpoint_sha256'].items()}
    ident = {'source_summary_sha256':digest(args.fit/'summary.json'),'support_bank_sha256':contract['bank_sha256'],
             'audit_plan_sha256':AUDIT_SHA,'old_measured_kl':old_kl,'source_checkpoint':source['checkpoint_sha256'],
             'scope':'Label-free post-refit KL calibration on the reused 24 support questions and original 384 positions; no parameter optimization.'}
    args.out.mkdir(parents=True,exist_ok=True)
    if (args.out/'summary.json').is_file():
        return
    if KL_WINDOW[0]<=old_kl<=KL_WINDOW[1]:
        atomic_json(args.out/'summary.json',{'status':'ORIGINAL_IN_TARGET','identity':ident,'chosen_scale':1.,
                    'selected_kl':old_kl,'checkpoint':str(args.fit/'checkpoints'),'checkpoint_sha256':original_artifact,
                    'allocated_gpu_h':0.})
        return
    pilot = bool(source.get('fit96_checkpoint_sha256'))
    initial_checkpoint = 'fit96_checkpoint' if pilot else 'checkpoints'
    if pilot:
        for file,sha in source['fit96_checkpoint_sha256'].items():
            if digest(args.fit/file)!=sha:
                raise ValueError(f'Frozen fit96 artifact drift: {file}')
        ident['scope'] = ('Scale selection on isolated cal24 using saved fit96 factors. The chosen factor is applied '
                          'once to frozen full120 factors and audited on those same 384 support positions.')
        ident['fit96_checkpoint_sha256'] = source['fit96_checkpoint_sha256']
    torch,peft,transformers = verify_environment(args)
    if (os.environ.get('CUDA_VISIBLE_DEVICES')!=args.gpu_uuid or torch.cuda.device_count()!=1 or
            f'GPU-{torch.cuda.get_device_properties(0).uuid}'!=args.gpu_uuid):
        raise ValueError('Expected the same physical training card')
    bank = audit_bank(load_data(args.bank))
    cfg = read_json(args.fit/'checkpoints/peft/adapter_config.json')
    if cfg.get('rank_pattern') or cfg.get('alpha_pattern') or cfg.get('use_rslora'):
        raise ValueError('Uniform external alpha scaling requires an ordinary uniform-rank PEFT LoRA')
    start = perf_counter()
    device = torch.device('cuda:0')
    base = transformers.AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,
                  attn_implementation='sdpa',device_map={'':str(device)},local_files_only=True).eval()
    base.requires_grad_(False)
    model = peft.PeftModel.from_pretrained(base,args.fit/initial_checkpoint/'peft',is_trainable=False).eval()
    modules = [module for module in model.get_base_model().modules() if hasattr(module,'lora_A')]
    if len(modules)!=len(contract['targets']):
        raise RuntimeError('Reload did not reproduce original adapter depth')
    raw_exit_path = args.fit/'checkpoints/exit.pt'
    stored_exit = torch.load(raw_exit_path,map_location='cpu',weights_only=True) if raw_exit_path.is_file() else None
    starting_exit = (torch.load(args.fit/initial_checkpoint/'exit.pt',map_location='cpu',weights_only=True)
                     if stored_exit else None)
    exits = ({k:starting_exit[k].to(device=device,dtype=torch.float32) for k in ('A','B')} if starting_exit else {})
    objective = MeanObjective(torch,model,device,exits)
    with torch.inference_mode(),model.disable_adapter():
        refs = [torch.log_softmax(objective.bank_logits(prompt,ids,pos,with_exit=False),dim=-1).cpu()
                for _,_,pos,prompt,ids in bank]
    orig_b = exits['B'].clone() if exits else None
    measured = {}
    for scale in SCALES:
        for module in modules:
            module.set_scale('default',scale)
        if exits:
            exits['B'].copy_(orig_b*scale)
        measured[scale] = policy_kl(objective,bank,refs)
    anchored = source['chosen']['kl']['mean_nats'] if pilot else old_kl
    if not math.isclose(anchored,measured[1.]['mean_nats'],rel_tol=.02,abs_tol=.0001):
        raise ArithmeticError('Unscaled calibration policy did not reproduce its archived KL after reload')
    chosen = scale_choice({s:v['mean_nats'] for s,v in measured.items()},pilot=pilot)
    chosen_on_pilot = chosen if pilot else None
    if pilot and chosen is not None:
        from safetensors.torch import load_file
        peft.set_peft_model_state_dict(model,load_file(str(args.fit/'checkpoints/peft/adapter_model.safetensors')))
        for module in modules:
            module.set_scale('default',chosen)
        if exits:
            exits['A'].copy_(stored_exit['A'].to(device=device,dtype=torch.float32))
            exits['B'].copy_(stored_exit['B'].to(device=device,dtype=torch.float32)*chosen)
        refit_audit = policy_kl(objective,bank,refs)
        eligible_kl = refit_audit['mean_nats']
        if eligible_kl>KL_LIMIT:
            chosen = 1. if old_kl<=KL_LIMIT else None
            eligible_kl = old_kl if chosen is not None else None
    else:
        refit_audit = None
        eligible_kl = measured[chosen]['mean_nats'] if chosen is not None else None
    checkpoint = args.fit/'checkpoints'
    artifact = original_artifact
    if chosen is not None and chosen!=1.:
        checkpoint = args.out/'checkpoints'
        target = checkpoint/'peft'
        target.mkdir(parents=True,exist_ok=True)
        cfg['lora_alpha'] = int(cfg['lora_alpha']*chosen)
        atomic_json(target/'adapter_config.json',cfg)
        shutil.copyfile(args.fit/'checkpoints/peft/adapter_model.safetensors',target/'adapter_model.safetensors')
        if stored_exit:
            torch.save(stored_exit|{'B':stored_exit['B']*chosen},checkpoint/'exit.pt')
        artifact = {str(p.relative_to(checkpoint)):digest(p) for p in checkpoint.rglob('*') if p.is_file()}
    torch.cuda.synchronize()
    elapsed = perf_counter()-start
    atomic_json(args.out/'summary.json',{'status':'COMPLETE' if chosen is not None else 'NO_ELIGIBLE_SCALE',
        'identity':ident,'gpu_uuid':args.gpu_uuid,'kl_by_scale':{str(s):v for s,v in measured.items()},
        'chosen_scale':chosen,'selected_kl':eligible_kl,'fit96_chosen_scale':chosen_on_pilot,'scaled_refit_audit':refit_audit,
        'chosen_in_target':KL_WINDOW[0]<=eligible_kl<=KL_WINDOW[1] if chosen is not None else False,
        'checkpoint':str(checkpoint) if chosen is not None else None,'checkpoint_sha256':artifact if chosen is not None else None,
        'allocated_gpu_h':elapsed/3600,'wall_s':elapsed})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('fit','bank','model','peft-source','peft-receipt','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--gpu-uuid',required=True)
    run(cli.parse_args())
