#!/usr/bin/env python3
"""Isolated Countdown support fit/calibration for three native depth comparisons."""

import argparse
from hashlib import sha256
from math import isfinite
from pathlib import Path
from time import perf_counter

from cache_turn37_exit_features import batch_features,save_torch
from formal_discovery import atomic_json,digest,read_json
from turn37_exit_heads import checkpoint,initialize
from turn37_exit_heads_v2 import StreamedLMHead
from turn37_peft_dpo import verify_environment
from turn38_countdown import GPU_UUID,HERE,MODEL_SHA,TOKENIZER_SHA,cap_offsets,guard_gpu,scoring
from turn38_ln_dpo import BETA,evaluate_preference,train_epoch
from turn38_peft_depth import MeanObjective,epoch_fit

SOURCE=HERE/'gpu_runs/method_sprint/turn38_countdown_source'
OLD_TRAIN=HERE/'gpu_runs/method_sprint/bks/turn38_countdown/training.json'
SUPPORT_SHA='5962ffdcb844878be3d2a4e67e5645baafe445783494ff90123a0906025dd464'
DEV_SHA='a3109150aaefd42bc429e63e1c84eb2c6683a49e4dd7416687d1a90b0c1f20b9'
OLD_TRAIN_SHA='8a2ffb6f5a0b302771fee1ddce71ebd61b78777d3303c1fe4987fac3f0eb9ac5'
TARGET=(.008,.015)
MID=sum(TARGET)/2
SEED=390013
EXIT_LR=.00025
LORA_LR=.0003
RANK=8
ARMS=('exit32','last2','full')


def split_paired_questions(rows):
    ids=[r['puzzle']['source_row_id'] for r in rows]
    if len(rows)!=38 or len(set(ids))!=38:
        raise ValueError('Countdown fit/calibration expects all 38 unique author-verified mixed questions')
    ordered=sorted(rows,key=lambda r:sha256(f'turn39-countdown-cal:{r["puzzle"]["source_row_id"]}'.encode()).digest())
    return ordered[10:],ordered[:10]


def choose_scale(values):
    eligible=[(scale,value) for scale,value in values.items() if isfinite(value) and TARGET[0]<=value<=TARGET[1]]
    return min(eligible,key=lambda pair:(abs(pair[1]-MID),pair[0]))[0] if eligible else None


def prepare(out):
    if (digest(SOURCE/'support_pairs.json')!=SUPPORT_SHA or digest(SOURCE/'dev64.json')!=DEV_SHA
            or digest(OLD_TRAIN)!=OLD_TRAIN_SHA):
        raise ValueError('Input is not the isolated frozen Turn38 Countdown evidence')
    support=read_json(SOURCE/'support_pairs.json'); fit=read_json(OLD_TRAIN)
    exclusions={(e['q'],*e['pair']) for e in fit['official_disagreements_excluded']}
    rows=[]
    for before in support['questions']:
        pairs=[p for p in before['pairs'] if (before['q'],*p) not in exclusions]
        if not pairs:continue
        used={i for pair in pairs for i in pair}
        rows.append(before|{'pairs':pairs,'tickets':[r for r in before['tickets'] if r['member'] in used]})
    if sum(len(q['pairs']) for q in rows)!=50:
        raise ValueError('Author-verified support pair count changed')
    train,cal=split_paired_questions(rows)
    for group in (train,cal):
        group.sort(key=lambda r:r['q'])
    cal_plan=[]
    for q in cal:
        slot=min(a for a,_ in q['pairs']); ticket=next(x for x in q['tickets'] if x['member']==slot)
        cal_plan.append({'q':q['q'],'slot':slot,'positions':cap_offsets(ticket['tokens'])})
    data={'train_questions':train,'calibration_questions':cal,'calibration_plan':cal_plan,
          'source_support_sha256':SUPPORT_SHA,'source_turn38_training_sha256':OLD_TRAIN_SHA,
          'dev_export_sha256':DEV_SHA,'refit_including_calibration':False,'test_used':False}
    path=out/'training_bank.json'
    if path.exists() and read_json(path)!=data:
        raise ValueError('Refusing to change the frozen Countdown fit/calibration split')
    atomic_json(path,data)
    print('frozen bank',digest(path),'fit/cal pairs',sum(len(x['pairs']) for x in train),sum(len(x['pairs']) for x in cal),flush=True)


def calibrate(measure):
    values={0.:0.}
    scores={}
    def record(scale):
        rows=measure(scale)
        if len(rows)!=10 or not all(isfinite(r) for r in rows):
            raise ValueError('Expected ten finite question-wise exact raw-vocabulary KL values')
        scores[scale]=rows; values[scale]=sum(rows)/len(rows)
    for scale in (1.,.5,2.,.25,4.,.125,8.,16.):
        record(scale)
        if choose_scale(values) is not None:break
        if min(values.values())<=MID<=max(values.values()):break
    for _ in range(8):
        if choose_scale(values) is not None:break
        crossings=[(a,b) for a,b in zip(sorted(values),sorted(values)[1:]) if (values[a]-MID)*(values[b]-MID)<=0]
        if not crossings:break
        a,b=min(crossings,key=lambda x:x[1]-x[0]); record((a+b)/2)
    choice=choose_scale(values)
    return {'selected_scale':choice,'mean_kl':values[choice] if choice is not None else None,
            'target':list(TARGET),'candidate_mean_kl':{str(k):v for k,v in values.items()},
            'selected_per_question_kl':scores.get(choice),'calibration_questions':10}


def record_progress(out,**fields):
    atomic_json(out/'status.json',fields)


def training(args):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer

    guard_gpu(torch)
    if digest(args.bank)!=args.bank_sha or digest(args.model/'config.json')!=MODEL_SHA or digest(args.model/'tokenizer.json')!=TOKENIZER_SHA:
        raise ValueError('Training inputs or frozen Qwen files changed')
    data=read_json(args.bank)
    if (data['source_support_sha256']!=SUPPORT_SHA or data['source_turn38_training_sha256']!=OLD_TRAIN_SHA
            or data['test_used'] or data['refit_including_calibration']):
        raise ValueError('Only the isolated support archive and never the calibration rows may be optimized')
    train_rows,cal_rows=data['train_questions'],data['calibration_questions']
    if (len(train_rows),len(cal_rows))!=(28,10) or {r['q'] for r in train_rows}&{r['q'] for r in cal_rows}:
        raise ValueError('Calibration and fit questions overlap')
    if len(train_rows)+len(cal_rows)!=38 or sum(len(q['pairs']) for q in (*train_rows,*cal_rows))!=50:
        raise ValueError('Support fit/calibration changed the retained exact-author pairs')
    torch,peft,_=verify_environment(args)
    messages,official=scoring(args.archive_judge,args.official)
    out=args.out
    record_progress(out,status='MODEL_LOAD')
    start=perf_counter()
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    base=AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,device_map={'':'cuda'},
                      attn_implementation='sdpa',local_files_only=True).eval()
    base.requires_grad_(False)
    base.config.use_cache=False
    head=StreamedLMHead(base.get_output_embeddings().weight,8192)
    specs={}
    for row in (*train_rows,*cal_rows):
        q=row['q']; puzzle=row['puzzle']; prompt=tokenizer.apply_chat_template(messages(puzzle),tokenize=True,add_generation_prompt=True)
        tickets={x['member']:x for x in row['tickets']}
        if any(len(prompt)!=x['prompt_tokens'] for x in tickets.values()):
            raise ValueError('Original raw support prompt tokens changed')
        for a,b in row['pairs']:
            if not official(tickets[a]['text'],puzzle)['official_correct'] or official(tickets[b]['text'],puzzle)['official_correct']:
                raise ValueError('Real author-verifier proof does not match the 50 frozen pairs')
        specs[q]=(prompt,tickets)
    audit=[]
    ref_logits=[]
    frozen_hidden=[]
    with torch.inference_mode():
        for plan in data['calibration_plan']:
            q,slot,positions=(plan[k] for k in ('q','slot','positions'))
            prompt,choices=specs[q]; ids=choices[slot]['token_ids']
            if positions!=cap_offsets(len(ids)) or q not in {r['q'] for r in cal_rows}:
                raise ValueError('The exact shared isolated calibration coordinate plan changed')
            index=torch.tensor([len(prompt)-1+p for p in positions],device='cuda')
            seq=torch.tensor([prompt+ids[:max(positions)]],device='cuda')
            hidden=base.model(input_ids=seq,use_cache=False).last_hidden_state[0,index]
            logp=torch.log_softmax(base.get_output_embeddings()(hidden).float(),dim=-1)
            frozen_hidden.append(hidden.clone())
            ref_logits.append(logp.cpu()); audit.append((q,slot,positions,prompt,ids))
    torch.cuda.synchronize()
    shared_s=perf_counter()-start
    fitted={}
    def kl_now(logits,idx):
        logp=torch.log_softmax(logits.float(),dim=-1); d=(logp.exp()*(logp-ref_logits[idx].to(logp.device))).sum(-1)
        return float(d.mean().clamp_min(0))
    exit_receipt=out/'exit32_training.json'
    if exit_receipt.exists():
        fitted['exit32']=read_json(exit_receipt)
        if digest(out/'exit32.pt')!=fitted['exit32']['checkpoint_sha256']:
            raise ValueError('Completed Exit-only checkpoint changed before resume')
    else:
        record_progress(out,status='CACHE_EXIT')
        t=perf_counter(); cache=[]
        with torch.inference_mode():
            for row in train_rows:
                q=row['q']; prompt,choices=specs[q]
                tickets=[{'slot':s,'token_ids':r['token_ids'],'positions':list(range(r['tokens']))} for s,r in choices.items()]
                slots=batch_features(torch,base,head,prompt,tickets,tokenizer.pad_token_id or tokenizer.eos_token_id)
                cache.append((q,row['pairs'],slots))
        torch.cuda.synchronize(); cache_s=perf_counter()-t
        params=initialize(torch,'rank',head.hidden,head.vocab,head.weight.device,rank=32)
        record_progress(out,status='EXIT_FIT')
        fit=train_epoch(torch,head,params,cache,torch.optim.Adam(params.values(),lr=EXIT_LR,foreach=False),SEED)
        with torch.no_grad(): objective=evaluate_preference(torch,head,params,cache)
        del cache
        def exit_measure(scale):
            with torch.inference_mode():
                return [kl_now(base.get_output_embeddings()(h).float()+((h.float()@params['A'])@params['B'])*scale,i)
                          for i,h in enumerate(frozen_hidden)]
        scale=calibrate(exit_measure)
        if scale['selected_scale'] is None:
            raise ValueError('Exit-only fit did not produce a supported in-band scale')
        params['B'].mul_(scale['selected_scale'])
        folded_exit=[kl_now(base.get_output_embeddings()(h).float()+(h.float()@params['A'])@params['B'],i)
                     for i,h in enumerate(frozen_hidden)]
        if not TARGET[0]<=sum(folded_exit)/len(folded_exit)<=TARGET[1]:
            raise ValueError('Serialized Exit factors left the fixed calibration KL band')
        exit_path=out/'exit32.pt'; save_torch(torch,exit_path,checkpoint(params))
        fitted['exit32']={'checkpoint_sha256':digest(exit_path),'train':fit,'train_loss_after':objective['q_macro_loss'],
                          'calibration':scale,'exported_per_question_kl':folded_exit,'cache_wall_s':cache_s}
        atomic_json(out/'exit32_training.json',fitted['exit32'])
    groups={q['q']:(specs[q['q']][0],{s:r['token_ids'] for s,r in specs[q['q']][1].items()},q['pairs']) for q in train_rows}
    from turn38_peft_depth import MeanObjective,epoch_fit
    refs=None
    for arm in ('last2','full'):
        done=out/f'{arm}_training.json'
        if done.exists():
            fitted[arm]=read_json(done)
            if any(digest(out/arm/f)!=h for f,h in fitted[arm]['checkpoint_sha256'].items()):
                raise ValueError(f'A completed frozen {arm} artifact changed before resume')
            continue
        started=perf_counter()
        record_progress(out,status='PEFT_FIT',arm=arm)
        torch.manual_seed(SEED+(1 if arm=='last2' else 2))
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        depth={'layers_to_transform':[26,27],'layers_pattern':['layers']} if arm=='last2' else {}
        model=peft.get_peft_model(base,peft.LoraConfig(r=RANK,lora_alpha=16,lora_dropout=0.,bias='none',
                             target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM',**depth))
        where={name for name,m in model.get_base_model().named_modules() if hasattr(m,'lora_A')}
        want={f'model.layers.{i}.self_attn.{name}' for i in (range(26,28) if arm=='last2' else range(28))
              for name in ('q_proj','v_proj')}
        if where!=want:
            raise ValueError('The official PEFT target set is not exactly the declared depth and q/v projections')
        obj=MeanObjective(torch,model,torch.device('cuda'),{})
        if refs is None:
            model.eval()
            with torch.inference_mode(),model.disable_adapter():
                refs={q:{slot:float(obj.mean_logp(prompt,ids)) for slot,ids in seq.items()}
                      for q,(prompt,seq,_) in groups.items()}
        trainable=[p for p in model.parameters() if p.requires_grad]
        fit=epoch_fit(obj,model,groups,refs,torch.optim.AdamW(trainable,lr=LORA_LR),7,trainable,1)
        model.eval(); modules=[m for m in model.modules() if hasattr(m,'lora_A')]
        if arm=='last2':
            from turn39_checkpoint_merge import merge_projection
            original=[m.get_base_layer().weight.detach().cpu().clone() for m in modules]
        def peft_measure(value):
            with torch.no_grad():
                if arm=='last2':
                    with model.disable_adapter():
                        try:
                            for m,before in zip(modules,original):
                                patch,_=merge_projection(torch,before,m.lora_A['default'].weight.detach().cpu(),
                                    m.lora_B['default'].weight.detach().cpu(),m.scaling['default']*value)
                                m.get_base_layer().weight.copy_(patch)
                            return [kl_now(obj.bank_logits(prompt,ids,positions),i)
                                     for i,(_,_,positions,prompt,ids) in enumerate(audit)]
                        finally:
                            for m,before in zip(modules,original):m.get_base_layer().weight.copy_(before)
                for m in modules:m.set_scale('default',value)
                return [kl_now(obj.bank_logits(prompt,ids,positions),i)
                        for i,(_,_,positions,prompt,ids) in enumerate(audit)]
        scale=calibrate(peft_measure)
        if scale['selected_scale'] is None:
            raise ValueError(f'{arm} fit did not produce a supported in-band scale')
        with torch.no_grad():
            for m in modules:
                m.set_scale('default',1.)
                m.lora_B['default'].weight.mul_(scale['selected_scale'])
        exported=peft_measure(1.)
        if not TARGET[0]<=sum(exported)/len(exported)<=TARGET[1]:
            raise ValueError(f'{arm} exported weights left the in-band calibration window')
        path=out/arm; model.save_pretrained(path,safe_serialization=True)
        assets={f.name:digest(f) for f in sorted(path.iterdir()) if f.is_file()}
        torch.cuda.synchronize()
        fitted[arm]={'checkpoint_sha256':assets,'train':fit,'calibration':scale,'exported_per_question_kl':exported,
                    'calibrated_physical_merge':arm=='last2','target_modules':sorted(where),
                    'trainable_parameters':sum(p.numel() for p in trainable),'train_and_cal_gpu_s':perf_counter()-started}
        atomic_json(out/f'{arm}_training.json',fitted[arm])
        base=model.unload()
        base.eval()
        del obj,model,trainable,modules
        torch.cuda.empty_cache()
    result={'status':'COMPLETE','train_bank_sha256':args.bank_sha,'model_config_sha256':MODEL_SHA,'device_uuid':GPU_UUID,
            'train_questions':len(train_rows),'calibration_questions':len(cal_rows),
            'calibration_positions':sum(len(row[2]) for row in audit),'calibration_plan':data['calibration_plan'],
            'objective':'one full fit pass, equal question mass, beta=10, mean per-token policy-reference log ratio',
            'beta':BETA,'train_pairs':sum(len(q['pairs']) for q in train_rows),
            'calibration_pairs_not_trained':sum(len(q['pairs']) for q in cal_rows),
            'calibration_measure':'raw full-vocabulary KL(policy||base), equal over disjoint support questions',
            'shared_model_and_reference_calibration_gpu_s':shared_s,'arms':fitted,'test_used':False}
    atomic_json(out/'training.json',result)
    record_progress(out,status='TRAIN_COMPLETE')


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='stage',required=True)
    q=sub.add_parser('prepare');q.add_argument('--out',required=True,type=Path)
    q=sub.add_parser('train')
    for arg in ('model','out','bank','archive-judge','official','peft-source','peft-receipt'):
        q.add_argument('--'+arg,type=Path,required=True)
    q.add_argument('--bank-sha',required=True)
    args=p.parse_args()
    if args.stage=='prepare':prepare(args.out)
    else:training(args)


if __name__=='__main__':main()
