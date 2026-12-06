#!/usr/bin/env python3
"""Unlabeled support-calibrated entropy heating on the frozen MATH L5 dev panel."""

import argparse
import fcntl
import hashlib
from pathlib import Path
import numpy as np

from contrastive_runtime import ContrastiveRuntime, TOP_P
from formal_discovery import atomic_json, digest, read_json
from level5_dev import dev_manifest
from level5_rollout import compare_second, run_stage, score_callback
from math_pilot import freeze

BASE_T=.6
HOT_T=.9
CAL_TEMPERATURES=(.6,.7,.8,.9,1.,1.15,1.3,1.5,1.75,2.,2.5,3.,4.,6.,8.)
DEPTH_EDGES=(64,256,768)
SEED=991823
FIT_SEED=260541
ARMS=('base','entropy','random')
CONTEXT_CAP=2048
L5_MODEL='7463bb0ea78315365e6c6b74de4e73bbcc8359dfb0c5a737584e077d42c0b03c'


def position_seed(seed,stream,assignment):
    slot,q=assignment
    return int(np.random.SeedSequence((seed,stream,slot,q,0x52414e44)).generate_state(1,dtype=np.uint64)[0])


def stratified_offsets(length,count,rng):
    if length <= 0 or count <= 0:
        raise ValueError('Support calibration requires nonempty realized token trajectories')
    edges=np.linspace(0,length,min(length,count)+1,dtype=int)
    return [int(rng.integers(left,right)) for left,right in zip(edges[:-1],edges[1:])]


def question_weights(ids):
    _,inverse,counts=np.unique(ids,return_inverse=True,return_counts=True)
    if not len(counts):
        raise ValueError('Missing support questions')
    return 1./(len(counts)*counts[inverse])


def matched_calibration(ids,positions,entropy,kl):
    """One global entropy threshold, with depth matching only in the random policy."""
    weights=question_weights(ids)
    order=np.argsort(entropy,kind='stable')
    threshold=float(entropy[order[np.searchsorted(np.cumsum(weights[order]),.9-1e-12)]])
    high=entropy>threshold
    levels=np.searchsorted(DEPTH_EDGES,positions,side='right')
    counts=np.bincount(levels,weights=weights,minlength=len(DEPTH_EDGES)+1)
    triggered=np.bincount(levels,weights=weights*high,minlength=len(counts))
    rates=np.divide(triggered,counts,out=np.zeros_like(counts),where=counts>0)
    target=float(np.sum(weights*high*kl[:,CAL_TEMPERATURES.index(HOT_T)]))
    candidates=np.array([float(np.sum(weights*rates[levels]*column)) for column in kl.T])
    if not np.isfinite(candidates).all() or np.any(np.diff(candidates)<-1e-6):
        raise ValueError('Nonfinite or nonmonotone support KL for scalar temperature')
    candidates=np.maximum.accumulate(candidates)
    match=float(np.interp(target,candidates,CAL_TEMPERATURES))
    estimated=float(np.interp(match,CAL_TEMPERATURES,candidates))
    return {'threshold':threshold,'calibration_entropy_quantile':.9,'base_temperature':BASE_T,
            'entropy_temperature':HOT_T,'random_temperature':match,'target_global_pre_top_p_kl':target,
            'random_expected_pre_top_p_kl_interpolated':estimated,
            'random_expected_absolute_error':abs(target-estimated),'calibration_position_mass_by_depth':counts.tolist(),
            'calibration_rate_by_depth':rates.tolist(),'global_fit_gate_rate':float(np.sum(weights*high)),
            'depth_edges':list(DEPTH_EDGES),'support_positions':len(entropy),'support_qs':len(np.unique(ids)),
            'random_KL_grid':dict(zip(map(str,CAL_TEMPERATURES),candidates.tolist()))}


def entropy_and_kl(logits,temperatures,torch):
    shifted=logits-logits.amax(dim=-1,keepdim=True)
    baseline=shifted/BASE_T
    logz=baseline.logsumexp(dim=-1)
    probability=(baseline-logz[:,None]).exp()
    expectation=(probability*shifted).sum(dim=-1)
    entropy=(logz-expectation/BASE_T).clamp_min(0.)
    values=[]
    for temperature in temperatures:
        if temperature==BASE_T:
            values.append(torch.zeros_like(entropy))
        else:
            logz_hot=(shifted/temperature).logsumexp(dim=-1)
            values.append((logz_hot-logz+(1./BASE_T-1./temperature)*expectation).clamp_min(0.))
    return entropy,torch.stack(values,dim=1)


class LeverRuntime(ContrastiveRuntime):
    def generate(self,panel,assignments,*,lever='base',**kwargs):
        if lever not in ('base','noop','entropy','random'):
            raise ValueError('Unknown frozen entropy lever')
        if lever=='base':
            return super().generate(panel,assignments,**kwargs)
        torch=self.torch
        cap=kwargs.get('max_tokens') or self.contract['max_tokens']
        stream=kwargs.get('stream',0)
        limits=kwargs.get('ticket_caps') or [cap]*len(assignments)
        t=HOT_T if lever=='entropy' else self.calibration['random_temperature'] if lever=='random' else BASE_T
        if kwargs.get('temperature')!=BASE_T:
            raise ValueError('Entropy lever requires the common frozen baseline temperature')
        self._policy=lever
        self._temperature=t
        self._step=0
        self._active=torch.ones(len(assignments),device=self.device,dtype=torch.bool)
        self._terminals=torch.tensor(self.eos_token_ids,device=self.device)
        self._length_limit=torch.tensor(limits,device=self.device)
        self._entropy_ledger=torch.zeros((len(DEPTH_EDGES)+1,len(assignments),3),device=self.device)
        if lever=='random':
            bank=[np.random.default_rng(position_seed(self.contract['seed'],stream,assignment))
                  .random(cap,dtype=np.float32) for assignment in assignments]
            self._random=torch.from_numpy(np.stack(bank,axis=1)).to(self.device)
        try:
            rows,features=super().generate(panel,assignments,**kwargs)
            ledger=self._entropy_ledger.cpu().numpy().transpose((1,0,2))
            for row,record in zip(rows,ledger):
                if sum(record[:,0])!=row['tokens']:
                    raise ValueError('Live-policy ledger disagrees with emitted token count')
                row['live_entropy_ledger']={'positions_by_depth':record[:,0].astype(int).tolist(),
                    'heated_by_depth':record[:,1].astype(int).tolist(),'kl_sum_by_depth':record[:,2].tolist()}
            return rows,features
        finally:
            self._policy='base'
            self._random=None

    def _sample_next(self,logits,temperature,uniforms):
        mode=getattr(self,'_policy','base')
        if mode=='base':
            return super()._sample_next(logits,temperature,uniforms)
        torch=self.torch
        entropy,kl=entropy_and_kl(logits,(self._temperature,),torch)
        depth=int(np.searchsorted(DEPTH_EDGES,self._step,side='right'))
        mask=(self._random[self._step] < self.calibration['calibration_rate_by_depth'][depth] if mode=='random' else
              entropy>self.calibration['threshold'])
        mask &= self._active
        # Preserve native scalar-division semantics at the cold positions,
        # including in the no-op arm. Branching cannot perturb their softmax.
        scaled=torch.where(mask[:,None],logits/self._temperature,logits/temperature)
        values,indices=torch.sort(scaled,descending=True,dim=-1)
        cdf=values.softmax(dim=-1).cumsum(dim=-1)
        end=torch.searchsorted(cdf,torch.full_like(uniforms,TOP_P)).clamp_max(cdf.shape[1]-1)
        target=uniforms*cdf.gather(1,end)
        sample=torch.minimum(torch.searchsorted(cdf,target,right=True),end)
        answer=indices.gather(1,sample).squeeze(1)
        selected=torch.where(mask,kl[:,0],torch.zeros_like(entropy))
        self._entropy_ledger[depth,:,0]+=self._active
        self._entropy_ledger[depth,:,1]+=mask
        self._entropy_ledger[depth,:,2]+=selected
        self._step+=1
        self._active &= ~torch.isin(answer,self._terminals) & (self._step < self._length_limit)
        return answer


def verify_support(source,manifest,n):
    summary=read_json(source/'summary.json')
    if (summary['contract_sha256']!=digest(source/'contract.json') or summary['status']!='COMPLETE'
            or read_json(source/'contract.json')['split_sha256']!=manifest):
        raise ValueError('Support prefix archive does not match the frozen manifest')
    rows={}
    for name,hashes in summary['covered_file_hashes'].items():
        path=source/'ballots'/f'{name}.json'
        if digest(path)!=hashes['ballots_sha256']:
            raise ValueError(f'Raw archived support trace changed: {name}')
        for row in read_json(path)['rows']:
            key=(row['q'],row['member'])
            if key in rows:
                raise ValueError('Duplicate support trace')
            rows[key]=row['token_ids']
    if set(rows)!={(q,i) for q in range(n) for i in range(8)}:
        raise ValueError('Original 120×8 support archive is incomplete')
    return rows,digest(source/'summary.json')


def support_plan(rows,n,questions=48,draws=2,positions=16):
    rng=np.random.default_rng(FIT_SEED)
    picks=sorted(rng.choice(n,size=questions,replace=False))
    starts=[]
    for q in picks:
        for slot in range(draws):
            tokens=rows[q,slot]
            starts.append((int(q),slot,tokens,stratified_offsets(len(tokens),positions,rng)))
    return starts


def support_trace(runtime,plan,temperatures):
    torch,model=runtime.torch,runtime.model
    head=model.get_output_embeddings()
    arrays=[[] for _ in range(4)]
    with torch.inference_mode():
        for q,_,tokens,offsets in plan:
            ids=runtime.tokenizer.encode(runtime.prompts['support'][q],add_special_tokens=False)
            if not ids:
                raise ValueError('Empty support prompt')
            full=torch.tensor([ids+tokens[:max(offsets)]],device=runtime.device)
            hidden=model.model(input_ids=full,attention_mask=torch.ones_like(full),use_cache=False).last_hidden_state[0]
            for i in range(0,len(offsets),16):
                sub=offsets[i:i+16]
                selected=torch.tensor([len(ids)-1+x for x in sub],device=runtime.device)
                entropy,kl=entropy_and_kl(head(hidden[selected]).float(),temperatures,torch)
                arrays[0].extend([q]*len(sub))
                arrays[1].extend(sub)
                arrays[2].extend(entropy.cpu().numpy())
                arrays[3].extend(kl.cpu().numpy())
    return tuple(np.asarray(a) for a in arrays)


def aggregate_realized(stage):
    keys=('positions_by_depth','heated_by_depth','kl_sum_by_depth')
    data=[row['live_entropy_ledger'] for group in stage['questions'] for row in group if row['dispatched']]
    result={key:np.sum([entry[key] for entry in data],axis=0).tolist() for key in keys}
    n,m,k=map(lambda key:np.asarray(result[key]),keys)
    result['realized_gate_rate']=float(sum(m)/sum(n))
    result['realized_gate_rate_by_depth']=np.divide(m,n,out=np.zeros_like(n,dtype=float),where=n>0).tolist()
    result['actual_on_policy_pre_top_p_mean_kl']=float(sum(k)/sum(n))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ('model','checkout','dev-manifest','support-manifest','source','out'):
        parser.add_argument(f'--{field}',required=True,type=Path)
    parser.add_argument('--preflight',action='store_true')
    args=parser.parse_args()
    dev=dev_manifest(args.dev_manifest)['dev']
    support_in=read_json(args.support_manifest)
    support=support_in['support']
    if set(support_in)!={'support','provenance'} or len(support)!=120:
        raise ValueError('Expected original support-only export')
    dev_sha,support_sha=digest(args.dev_manifest),digest(args.support_manifest)
    rows,source_sha=verify_support(args.source,support_sha,120)
    if (digest(args.model/'config.json')!=L5_MODEL or
        support_in['provenance']['parent_formal_split_sha256']!=
             read_json(args.dev_manifest)['provenance']['parent_formal_split_sha256']):
        raise ValueError('Expected the same frozen Qwen and dev/support split')
    plan=support_plan(rows,len(support))
    contract={'status':'READY','dev_manifest_sha256':dev_sha,'support_manifest_sha256':support_sha,
              'support_archive_sha256':source_sha,'shared_stage_scope':'fresh one-time same-device Base 2 slots',
              'model_config_sha256':L5_MODEL,'stage1_slots':2,'suffix_slots':2,'per_ticket_cap':2048,'ingress':16,
              'temperature':BASE_T,'temperature_high':HOT_T,'top_p':TOP_P,'locked_test_opened':False,
              'support_plan_sha256':hashlib.sha256(str(plan).encode()).hexdigest(),
              'implementation_sha256':digest(Path(__file__))}
    args.out.mkdir(parents=True,exist_ok=True)
    freeze(args.out/'preflight.json',contract)
    if args.preflight:
        print('LEVER1_PREFLIGHT_OK')
        return 0
    with (args.out/'worker.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return run(args,contract,dev,support,plan)


def run(args,contract,dev,support,plan):
    from time import perf_counter
    import os
    import torch
    import transformers

    gpu=os.environ.get('THRIFT_LOCKED_GPU_UUID')
    if not gpu or gpu!=os.environ.get('CUDA_VISIBLE_DEVICES') or torch.cuda.device_count()!=1:
        raise ValueError('Expected one leased physical accelerator')
    runtime_identity={'device_uuid':gpu,'device':torch.cuda.get_device_name(0),'torch':str(torch.__version__),
            'transformers':str(transformers.__version__),
            'runtime_sha256':digest(Path(__file__).with_name('contrastive_runtime.py')),
            'runtime':'torch BF16 SDPA; cached autoregressive top-p'}
    freeze(args.out/'contract.json',contract|runtime_identity)
    atomic_json(args.out/'progress.json',{'status':'RUNNING','stage':'support_calibration'})
    runtime=LeverRuntime({'model':str(args.model),'official_checkout':str(args.checkout),'task':'math_pilot',
        'seed':SEED,'max_tokens':CONTEXT_CAP},{'support':support,'dev':dev,'test':[]},layers=(14,),
        messages=lambda row:row['messages'],score=score_callback)
    calibration_path=args.out/'temperature_calibration.json'
    if calibration_path.exists():
        calibration=read_json(calibration_path)
    else:
        start=perf_counter()
        ids,offsets,entropy,kls=support_trace(runtime,plan,CAL_TEMPERATURES)
        calibration=matched_calibration(ids,offsets,entropy,kls)
        ids,offsets,entropy,exact=support_trace(runtime,plan,(calibration['random_temperature'],))
        levels=np.searchsorted(DEPTH_EDGES,offsets,side='right')
        expected=float(np.sum(question_weights(ids)*np.asarray(calibration['calibration_rate_by_depth'])[levels]*exact[:,0]))
        target=calibration['target_global_pre_top_p_kl']
        calibration|={'random_exact_expected_pre_top_p_kl':expected,
                      'random_support_relative_kl_error':float(abs(expected-target)/target) if target>0 else None,
                      'calibration_generation_wall_s':perf_counter()-start,
                      'calibration_scope':'frozen support-only, labels unused, exact common archived prefixes',
                      'support_fit_trajectories':len(plan)}
        freeze(calibration_path,calibration)
    if calibration['random_support_relative_kl_error'] is None or calibration['random_support_relative_kl_error']>.25:
        atomic_json(args.out/'progress.json',{'status':'SUPPORT_MATCH_FAILED','stage':'support_calibration'})
        return 3
    runtime.calibration=calibration
    atomic_json(args.out/'progress.json',{'status':'RUNNING','stage':'eight_dev_noop_identity'})
    ledgers={}
    for mode in ('base','noop'):
        ledgers[mode]=run_stage(runtime,'dev',dev[:8],args.out/'noop_check'/mode,action={'lever':mode},
            action_sha256=f'{mode}/{digest(calibration_path)}',stage='second',manifest_sha256=contract['dev_manifest_sha256'],
            temperature=BASE_T,slots=1,cap=CONTEXT_CAP,budget=4096,runtime_provenance=runtime_identity)
    lhs,rhs=(ledgers[m]['questions'] for m in ('base','noop'))
    mismatches=[q for q,(a,b) in enumerate(zip(lhs,rhs)) if a[0]['token_ids']!=b[0]['token_ids']]
    atomic_json(args.out/'noop_identity.json',{'status':'PASS' if not mismatches else 'RUNTIME_MISMATCH',
        'token_mismatch_qids':mismatches,'question_count':8,'same_rng_and_shape':True,
        'source_summary_sha256':{k:v['summary_sha256'] for k,v in ledgers.items()}})
    if mismatches:
        atomic_json(args.out/'progress.json',{'status':'RUNTIME_MISMATCH','stage':'eight_dev_noop_identity'})
        return 4
    atomic_json(args.out/'progress.json',{'status':'RUNNING','stage':'same_device_shared_two_slot_base'})
    shared=run_stage(runtime,'dev',dev,args.out/'dev64/shared',action_sha256='shared_base_two_slots',
        stage='shared',manifest_sha256=contract['dev_manifest_sha256'],temperature=BASE_T,slots=2,cap=CONTEXT_CAP,
        runtime_provenance=runtime_identity)
    for mode in ARMS:
        atomic_json(args.out/'progress.json',{'status':'RUNNING','stage':f'{mode}_two_slot_suffix'})
        ledgers[mode]=run_stage(runtime,'dev',dev,args.out/'dev64'/mode,action={'lever':mode},
            action_sha256=f'{mode}/{digest(calibration_path)}',stage='second',manifest_sha256=contract['dev_manifest_sha256'],
            temperature=BASE_T,slots=2,cap=CONTEXT_CAP,budget=4096,runtime_provenance=runtime_identity)
    result={'status':'COMPLETE','contract_sha256':digest(args.out/'contract.json'),
        'baseline_vs_entropy':compare_second(shared,ledgers['base'],ledgers['entropy']),
        'random_vs_entropy':compare_second(shared,ledgers['random'],ledgers['entropy']),
        'actual_on_policy':{mode:aggregate_realized(ledgers[mode]) for mode in ('entropy','random')},
        'suffix_timing':{mode:{key:ledgers[mode][key] for key in ('generation_wall_s','generated_tokens','offers')}
                         for mode in ARMS},
        'shared_timing':{key:shared[key] for key in ('generation_wall_s','generated_tokens','offers')},
        'engine_setup_wall_s':runtime.setup_s,
        'same_device_two_stage_gpu_h':{mode:(shared['generation_wall_s']+ledgers[mode]['generation_wall_s'])/3600.
                                       for mode in ARMS},
        'no_locked_test':True,'calibration_sha256':digest(calibration_path)}
    comparisons=[result[key]['comparison']['normalized_uniform'] for key in ('baseline_vs_entropy','random_vs_entropy')]
    result['gain_gate']={'entropy_minus_base_net':comparisons[0]['rescued']-comparisons[0]['lost'],
                         'entropy_minus_random_net':comparisons[1]['rescued']-comparisons[1]['lost']}
    h,r=(result['actual_on_policy'][key]['actual_on_policy_pre_top_p_mean_kl'] for key in ('entropy','random'))
    result['cost_match']={'actual_random_vs_entropy_kl_relative_error':abs(r-h)/h if h>0 else None,
        'entropy_vs_base_generation_wall_ratio':ledgers['entropy']['generation_wall_s']/ledgers['base']['generation_wall_s'],
        'entropy_vs_random_generation_wall_ratio':ledgers['entropy']['generation_wall_s']/ledgers['random']['generation_wall_s']}
    result['gain_gate']['quality_pass']=(result['gain_gate']['entropy_minus_base_net']>=3 and
                                        result['gain_gate']['entropy_minus_random_net']>0)
    atomic_json(args.out/'summary.json',result)
    atomic_json(args.out/'progress.json',{'status':'COMPLETE','stage':'dev64_comparison'})
    return 0


if __name__=='__main__':
    raise SystemExit(main())
