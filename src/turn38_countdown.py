#!/usr/bin/env python3
"""Support-only length-normalized Exit-DPO and one-card Countdown dev64 evaluation."""

import argparse
from collections import Counter, defaultdict
import importlib.util
import json
from pathlib import Path
import os
import sys
from time import perf_counter

from blackbox_factorial import paired
from formal_discovery import atomic_json, digest, read_json


HERE=Path(__file__).resolve().parent
GPU_UUID='GPU-a535ac68-03b5-16cc-fa14-2f83d50c8a0a'
MODEL_SHA='7463bb0ea78315365e6c6b74de4e73bbcc8359dfb0c5a737584e077d42c0b03c'
TOKENIZER_SHA='c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539'
ARCHIVE_HANDLER_SHA='5bb5386ee7575099653161932046cd86027719bb043250289e515a88cf50da5e'
ARCHIVE_REWARD_SHA='083e4e340124b05186e03d5e056432377897c35a878d10d3f6ef8d6f7905a11c'
OFFICIAL_REWARD_SHA='bd643eec8ee1b1e0033933da2ced8ebfc83e7a78895945172094b7b49ac3caaf'
SOURCE_DECLARED_SPLIT_SHA='411f024554a010e7ad78cd24f270ee9fa123d8dd2ede6d9f4c5cf4a0ffe93a17'
SEED=380036
MAX_NEW=1024
SLAB=24
LR=.0005
MODES=(('greedy_k1',1,0.),('sample_k1',1,.3),('sample_k4',4,.3),('sample_k10',10,.3))


def support_dev_projection(path):
    lines=[]
    with path.open() as handle:
        for line in handle:
            if line.startswith('  "test":'):
                break
            lines.append(line)
        else:
            raise ValueError('The archived pretty-printed split must expose a test boundary after support and dev')
    source=json.loads(''.join(lines).rstrip().removesuffix(',')+'\n}')
    if set(source)!={'support','dev'}:
        raise ValueError('A projected training/eval split can contain only support and dev')
    return source


def choose_pairs(rows):
    eligible=[r for r in rows if r['answer'] and r['finish_reason']=='stop' and 0<r['tokens']<=MAX_NEW]
    pos=[r for r in eligible if r['correct']]
    neg=[r for r in eligible if not r['correct']]
    pairs=[]
    while pos and neg and len(pairs)<2:
        a,b=min(((a,b) for a in pos for b in neg),key=lambda p:(abs(p[0]['tokens']-p[1]['tokens']),p[0]['member'],p[1]['member']))
        pairs.append([a['member'],b['member']]); pos.remove(a); neg.remove(b)
    return pairs


def prepare(args):
    projected=support_dev_projection(args.split)
    support,dev=(projected[key] for key in ('support','dev'))
    if len(support)!=120 or len(dev)!=64:
        raise ValueError('Projected source must contain the original 120/64 Countdown panels')
    def key(row):
        return tuple(sorted(row['numbers'])),row['target']
    if (set(r['source_row_id'] for r in support)&set(r['source_row_id'] for r in dev)
            or {key(r) for r in support}&{key(r) for r in dev}):
        raise ValueError('Training and development Countdown puzzles must be disjoint by ID and numeric problem')
    receipts={}
    for line in args.receipt_pins.read_text().splitlines():
        sha,name=line.split(maxsplit=1)
        if not name.endswith('.json') or Path(name).name!=name or name in receipts:
            raise ValueError('Unexpected raw archival support receipt filename')
        receipts[name]=sha
    rows=defaultdict(list)
    for name,sha in receipts.items():
        path=args.receipts/name
        if digest(path)!=sha:
            raise ValueError('Copied support receipt changed: '+name)
        for r in read_json(path)['rows']:
            rows[r['q']].append(r)
    if len(receipts)!=60 or set(rows)!=set(range(120)):
        raise ValueError('Countdown source requires all 60 support-only raw receipt files')
    training=[]
    status=Counter()
    for q,item in enumerate(support):
        before=sorted(rows[q],key=lambda r:r['member'])
        if ([r['member'] for r in before]!=list(range(8)) or any(r['tokens']!=len(r['token_ids']) for r in before)
                or len({r['prompt_tokens'] for r in before})!=1):
            raise ValueError('An archived support question lost its eight original token-ID trajectories')
        pairs=choose_pairs(before)
        if pairs:
            slots={x for pair in pairs for x in pair}
            training.append({'q':q,'puzzle':item,'pairs':pairs,'tickets':[r for r in before if r['member'] in slots]})
        status['retained_pairs']+=len(pairs)
        status['archive_correct_tickets']+=sum(t['correct'] for t in before)
        status['natural_valid_correct_tickets']+=sum(t['correct'] and t['finish_reason']=='stop' and bool(t['answer']) for t in before)
        status['natural_valid_wrong_tickets']+=sum(not t['correct'] and t['finish_reason']=='stop' and bool(t['answer']) for t in before)
    args.out.mkdir(parents=True,exist_ok=True)
    payloads={'support_pairs.json':{'source_split_declared_sha256':SOURCE_DECLARED_SPLIT_SHA,
         'support_receipts_sha256':receipts,'support_source_ids':[r['source_row_id'] for r in support],
         'support_questions':120,'training_questions':len(training),'counts':dict(status),'questions':training},
        'dev64.json':{'dev':dev,'source_split_declared_sha256':SOURCE_DECLARED_SPLIT_SHA,
                      'support_holdout_overlap':0}}
    for name,payload in payloads.items():
        f=args.out/name
        if f.is_file() and read_json(f)!=payload:
            raise ValueError(f'Refusing to change prepared deployment input {name}')
        if not f.is_file(): atomic_json(f,payload)
    print('prepared',len(training),status['retained_pairs'],{n:digest(args.out/n) for n in payloads},flush=True)


def scoring(archive,official):
    handler=archive/'data_handlers/countdown.py'
    reward=archive/'utils/reward_score/countdown.py'
    if digest(handler)!=ARCHIVE_HANDLER_SHA or digest(reward)!=ARCHIVE_REWARD_SHA or digest(official)!=OFFICIAL_REWARD_SHA:
        raise ValueError('Countdown voter or official RandOpt reward module changed')
    sys.path.insert(0,str(archive))
    from data_handlers.countdown import CountdownHandler,SYSTEM_MESSAGE,USER_TEMPLATE
    spec=importlib.util.spec_from_file_location('official_countdown_reward',official)
    code=importlib.util.module_from_spec(spec); spec.loader.exec_module(code)
    parser=CountdownHandler()

    def messages(puzzle):
        return [{'role':'system','content':SYSTEM_MESSAGE},
                {'role':'user','content':USER_TEMPLATE.format(numbers=puzzle['numbers'],target=puzzle['target'])}]

    def grade(text,puzzle):
        answer,valid,why=parser.extract_answer_for_voting(text,puzzle['numbers'])
        key=answer if valid else ''
        return {'answer':key,'correct':bool(key and parser.is_voted_answer_correct(key,puzzle)),
                'official_correct':code.is_answer_correct(text,puzzle),
                'official_reward':code.compute_score(text,puzzle),
                'format_valid':bool(parser.extract_answer(text)),
                'rejection_reason':None if valid else why['reason']}
    return messages,grade


def cap_offsets(n):
    count=min(n,16)
    return [(i*(n-1))//(count-1) for i in range(count)] if count>1 else [0]


def guard_gpu(torch):
    if (os.environ.get('CUDA_VISIBLE_DEVICES')!='0' or torch.cuda.device_count()!=1 or
            f'GPU-{torch.cuda.get_device_properties(0).uuid}'!=GPU_UUID):
        raise ValueError('Track C requires leased physical BKS GPU0 only')


def train(args):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from cache_turn37_exit_features import batch_features,save_torch
    from turn37_exit_heads import checkpoint,initialize
    from turn37_exit_heads_v2 import StreamedLMHead
    from turn38_ln_dpo import BETA,train_epoch,evaluate_preference

    guard_gpu(torch)
    if digest(args.bank)!=args.bank_sha or digest(args.model/'config.json')!=MODEL_SHA or digest(args.model/'tokenizer.json')!=TOKENIZER_SHA:
        raise ValueError('Frozen training source, model or tokenizer changed')
    bank=read_json(args.bank)
    if len(bank['support_source_ids'])!=120 or bank['training_questions']!=len(bank['questions']):
        raise ValueError('Only the isolated fixed support bank can train Track C')
    messages,grade=scoring(args.archive_judge,args.official)
    atomic_json(args.out/'status.json',{'status':'TRAIN_MODEL_LOAD'})
    begin=perf_counter()
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,device_map={'':'cuda'},
        attn_implementation='sdpa',local_files_only=True).eval()
    model.requires_grad_(False)
    head=StreamedLMHead(model.get_output_embeddings().weight,8192)
    torch.cuda.synchronize(); setup_s=perf_counter()-begin
    cached=[]
    rejected=[]
    sampled=[]
    start=perf_counter()
    with torch.inference_mode():
        for row in bank['questions']:
            puzzle=row['puzzle']
            prompt=tokenizer.apply_chat_template(messages(puzzle),tokenize=True,add_generation_prompt=True)
            official={t['member']:grade(t['text'],puzzle) for t in row['tickets']}
            for t in row['tickets']:
                if (len(prompt)!=t['prompt_tokens'] or t['correct']!=official[t['member']]['correct']
                        or t['answer']!=official[t['member']]['answer']):
                    raise ValueError(f'Archived tokenizer/Countdown normalization identity changed at source={puzzle["source_row_id"]}')
            pairs=[(a,b) for a,b in row['pairs'] if official[a]['official_correct'] and not official[b]['official_correct']]
            rejected.extend({'q':row['q'],'pair':[a,b]} for a,b in row['pairs'] if (a,b) not in pairs)
            if not pairs:
                continue
            needed={x for p in pairs for x in p}
            tickets=[{'slot':t['member'],'token_ids':t['token_ids'],'positions':list(range(t['tokens']))}
                        for t in row['tickets'] if t['member'] in needed]
            slots=batch_features(torch,model,head,prompt,tickets,tokenizer.pad_token_id or tokenizer.eos_token_id)
            cached.append((row['q'],pairs,slots))
            first=slots[min(slots)]
            offsets=cap_offsets(first['total_tokens'])
            sampled.append((row['q'],*(first[k][offsets] for k in ('h','target','base_lz'))))
            if len(cached)%8==0:
                atomic_json(args.out/'status.json',{'status':'CACHING_PAIRED_SUPPORT','questions':len(cached)})
    torch.cuda.synchronize(); cache_s=perf_counter()-start
    if not cached:
        raise ValueError('Official verification found no eligible positive/wrong same-question pairs')
    params=initialize(torch,'rank',head.hidden,head.vocab,head.weight.device,rank=32)

    def common_kl():
        rows=[]
        with torch.no_grad():
            for q,h,t,z in sampled:
                h,t,z=(x.to(head.weight.device) for x in (h,t,z))
                _,kl,_,_=head.transformed_statistics(h,t,z,params,head.latent(h,params))
                rows.append({'support_q':q,'positions':len(h),'mean_nats':float(kl.mean())})
        return {'scope':'In-sample paired-question shortest slot, frozen evenly spaced original positions',
                'questions':len(rows),'mean_nats':sum(r['mean_nats'] for r in rows)/len(rows),'rows':rows}
    zero=common_kl()
    if abs(zero['mean_nats'])>1e-5 or params['B'].count_nonzero().item():
        raise ValueError('B=0 numerical control changed base output distribution')
    fixed=train_epoch(torch,head,params,cached,torch.optim.Adam(params.values(),lr=LR,foreach=False),SEED,
                      progress=lambda r:atomic_json(args.out/'status.json',{'status':'TRAIN','progress':r}))
    with torch.no_grad(): evidence=evaluate_preference(torch,head,params,cached)
    drift=common_kl()
    path=args.out/'exit_countdown.pt'; save_torch(torch,path,checkpoint(params))
    atomic_json(args.out/'training.json',{'status':'COMPLETE','source_sha256':args.bank_sha,'model_config_sha256':MODEL_SHA,
                'checkpoint_sha256':digest(path),'objective':'question-equal length-mean response log-ratio DPO',
                'beta':BETA,'lr':LR,'rank':32,'fixed_one_pass':True,'setup_wall_s':setup_s,
                'feature_wall_s':cache_s,'train':fixed,'in_sample_pair_loss':evidence,
                'B0_check':zero,'in_sample_output_kl':drift,'official_disagreements_excluded':rejected,
                'active_nonzero_B':bool(params['B'].count_nonzero().item()),'dev_opened_during_training':False})
    print('support fit COMPLETE',len(cached),sum(len(p) for _,p,_ in cached),drift['mean_nats'],flush=True)


def score_bank(ballots):
    votes=Counter(t['answer'] for t in ballots if t['answer'])
    winner=votes.most_common(1)[0][0] if votes else ''
    first=next((i+1 for i,t in enumerate(ballots) if t['official_correct']),len(ballots))
    return {'winner':winner,'winner_correct':any(t['answer']==winner and t['correct'] for t in ballots),
            'coverage':any(t['correct'] for t in ballots),'official_verified_coverage':any(t['official_correct'] for t in ballots),
            'official_verify_first_calls':first,'official_verify_first_tokens':sum(t['tokens'] for t in ballots[:first])}


def evaluate(args):
    import torch
    os.environ['VLLM_USE_V1']='0'
    from vllm import LLM,SamplingParams
    from importlib.metadata import version

    guard_gpu(torch)
    training=read_json(args.out/'training.json'); checkpoint_path=args.out/'exit_countdown.pt'
    if (training['status']!='COMPLETE' or digest(checkpoint_path)!=training['checkpoint_sha256']
        or digest(args.dev)!=args.dev_sha or digest(args.model/'config.json')!=MODEL_SHA
        or digest(args.model/'tokenizer.json')!=TOKENIZER_SHA or version('vllm')!='0.8.5.post1'):
        raise ValueError('Evaluation requires the frozen dev64 export, trained checkpoint and paired runtime')
    source=read_json(args.dev)
    dev=source['dev']
    if set(source)!={'dev','source_split_declared_sha256','support_holdout_overlap'} or len(dev)!=64 or len({r['source_row_id'] for r in dev})!=64:
        raise ValueError('Expected exactly the isolated disjoint Countdown dev64 export')
    messages,grade=scoring(args.archive_judge,args.official)
    begin=perf_counter()
    engine=LLM(model=str(args.model),dtype='bfloat16',tensor_parallel_size=1,max_model_len=2048,
        gpu_memory_utilization=.83,max_num_seqs=SLAB,max_num_batched_tokens=4096,
        enable_chunked_prefill=True,enable_prefix_caching=True,disable_log_stats=True,
        num_scheduler_steps=1,trust_remote_code=False)
    tokenizer=engine.get_tokenizer()
    prompts=[{'prompt_token_ids':tokenizer.apply_chat_template(messages(q),tokenize=True,add_generation_prompt=True)} for q in dev]
    if max(len(p['prompt_token_ids']) for p in prompts)+MAX_NEW>2048:
        raise ValueError('Countdown context expansion violates configured native service budget')
    model=engine.llm_engine.model_executor.driver_worker.model_runner.model
    processor=model.logits_processor
    native=processor._get_logits
    factors=torch.load(checkpoint_path,weights_only=True,map_location='cpu')
    a,b=(factors[key].cuda().float() for key in ('A','B'))
    live=False
    audit=Counter()
    scheduler=engine.llm_engine.scheduler[0]
    schedule=scheduler.schedule

    def observe_schedule():
        result=schedule()
        outputs=result[1]
        audit['scheduler_steps']+=1
        audit['preemptions']+=int(outputs.preempted)
        audit['max_sequences_observed']=max(audit['max_sequences_observed'],len(outputs.scheduled_seq_groups))
        return result

    scheduler.schedule=observe_schedule
    def corrected(hidden,lm_head,embedding_bias=None):
        raw=native(hidden,lm_head,embedding_bias)
        return raw.float()+((hidden.float()@a)@b) if live else raw
    processor._get_logits=corrected
    engine.generate(prompts[:2],SamplingParams(temperature=0,max_tokens=8),use_tqdm=False)
    torch.cuda.synchronize(); setup=perf_counter()-begin
    if audit['preemptions']:
        raise ValueError('Even the conservative Countdown smoke preempted; evaluation should not proceed')
    config={'dev_sha256':args.dev_sha,'checkpoint_sha256':training['checkpoint_sha256'],'gpu_uuid':GPU_UUID,
            'vllm':version('vllm'),'engine':'V0','cap':MAX_NEW,'slab':SLAB,'max_num_batched_tokens':4096,
            'seed':SEED,'modes':[name for name,_,_ in MODES],'test_used':False,'actual_same_card_only':True}
    atomic_json(args.out/'eval_contract.json',config)
    full={}
    for label in ('base','exit_ln_dpo'):
        live=label!='base'
        for mode,k,temp in MODES:
            if not engine.reset_prefix_cache():
                raise ValueError('Could not reset the native cache at the start of a matched mode')
            audit.clear()
            paths=[(q,slot,SEED+4096*slot+q) for q in range(len(dev)) for slot in range(k)]
            start=perf_counter(); gen_s=0.; raw=[]
            for first in range(0,len(paths),SLAB):
                part=paths[first:first+SLAB]
                opts=[SamplingParams(n=1,temperature=temp,top_p=.95 if temp else 1.,max_tokens=MAX_NEW,seed=seed) for q,slot,seed in part]
                begin=perf_counter()
                results=engine.generate([prompts[q] for q,_,_ in part],opts,use_tqdm=False)
                gen_s+=perf_counter()-begin
                if len(results)!=len(part) or audit['preemptions']:
                    raise ValueError('Incomplete or preempted native generation at the conservative Countdown slab')
                for (q,slot,seed),r in zip(part,results):
                    if list(r.prompt_token_ids)!=prompts[q]['prompt_token_ids'] or len(r.outputs)!=1:
                        raise ValueError('Native Countdown request lost frozen q/slot prompt alignment')
                    p=r.outputs[0]; tokens=list(p.token_ids)
                    raw.append({'q':q,'slot':slot,'seed':seed,'source_row_id':dev[q]['source_row_id'],'text':p.text,
                                'token_ids':tokens,'tokens':len(tokens),'finish_reason':p.finish_reason})
                atomic_json(args.out/'status.json',{'status':'EVAL','arm':label,'mode':mode,'decoded':len(raw),'tickets':len(paths)})
            wall=perf_counter()-start
            grade_start=perf_counter(); by_q=defaultdict(list)
            for r in raw:
                r.update(grade(r['text'],dev[r['q']]))
                by_q[r['q']].append(r)
            questions=[score_bank(by_q[q])|{'q':q,'source_row_id':dev[q]['source_row_id']} for q in range(64)]
            path=args.out/'arms'/label/f'{mode}.json'
            rec={'status':'COMPLETE','arm':label,'mode':mode,'rows':raw,'service_wall_s':wall,'generation_wall_s':gen_s,
                 'grading_wall_s':perf_counter()-grade_start,'native_scheduler':dict(audit),'questions':questions,
                 'generated_tokens':sum(r['tokens'] for r in raw),'truncated_tickets':sum(r['finish_reason']=='length' for r in raw)}
            atomic_json(path,rec)
            full[label,mode]=rec|{'receipt_sha256':digest(path)}
            print(label,mode,sum(r['winner_correct'] for r in questions),sum(r['official_verified_coverage'] for r in questions),
                  rec['generated_tokens'],f'{wall:.2f}s',dict(audit),flush=True)
    ledger={}
    ids=[q['source_row_id'] for q in dev]
    for mode,_,_ in MODES:
        results=[full[label,mode] for label in ('base','exit_ln_dpo')]
        a,b=(r['questions'] for r in results)
        arms={}
        for rec in results:
            qs=rec['questions']
            arms[rec['arm']]={'uniform_accuracy':sum(q['winner_correct'] for q in qs)/64,
                'official_verify_first_accuracy':sum(q['official_verified_coverage'] for q in qs)/64,
                'vote_coverage':sum(q['coverage'] for q in qs)/64,
                'verify_first_calls_offline':sum(q['official_verify_first_calls'] for q in qs)/64,
                'verify_first_tokens_offline':sum(q['official_verify_first_tokens'] for q in qs),
                'service_wall_s':rec['service_wall_s'],'generated_tokens':rec['generated_tokens'],
                'truncated_tickets':rec['truncated_tickets'],'native_scheduler':rec['native_scheduler'],
                'receipt_sha256':rec['receipt_sha256']}
        comparisons={}
        for field in ('winner_correct','official_verified_coverage'):
            result=paired([q[field] for q in b],[q[field] for q in a]); comparisons[field]=result|{
                'rescued_ids':[idx for idx,left,right in zip(ids,a,b) if right[field] and not left[field]],
                'lost_ids':[idx for idx,left,right in zip(ids,a,b) if left[field] and not right[field]]}
        ledger[mode]={'arms':arms,'exit_vs_base':comparisons}
    atomic_json(args.out/'summary.json',{'status':'COMPLETE','eval_contract_sha256':digest(args.out/'eval_contract.json'),
        'training_sha256':digest(args.out/'training.json'),'setup_wall_s':setup,'rows':ledger,
        'timing_scope':'Actual same-card full vote generation and decoding; verify-first counts are archived-ballot replay',
        'official_score':'Pinned RandOpt e4c7c293 raw correctness from formula under original reward code.'})
    atomic_json(args.out/'status.json',{'status':'COMPLETE'})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest='stage',required=True)
    p=subs.add_parser('prepare')
    for name in ('split','receipts','receipt-pins','out'):
        p.add_argument(f'--{name}',type=Path,required=True)
    for stage in ('train','eval'):
        p=subs.add_parser(stage)
        for name in ('out','model','archive-judge','official'):
            p.add_argument(f'--{name}',type=Path,required=True)
        panel='bank' if stage=='train' else 'dev'
        p.add_argument(f'--{panel}',type=Path,required=True)
        p.add_argument(f'--{panel}-sha',required=True)
    args=parser.parse_args()
    {'prepare':prepare,'train':train,'eval':evaluate}[args.stage](args)


if __name__=='__main__':
    main()
