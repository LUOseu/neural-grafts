#!/usr/bin/env python3
"""Merged-weight MATH dev-only repeat-seed evaluation under zero preemptions."""

import argparse
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

from formal_discovery import atomic_json,digest,read_json
from level5_synthesis_race import prompt_record
from turn37_data import DEV_SHA
from turn38_zero_preempt_eval import UUIDS,ZeroEvaluator

PRIMARY,SECOND=370633,390729
CORE=('base','last2','full')
ARMS=(*CORE,'last4','joint','joint_tail_only')


def cells_for(profile,arm):
    modes={'low':[(1,True),(4,False)],'k8':[(8,False)],'k12':[(12,False)],
           'all':[(1,True),(4,False),(8,False),(12,False)]}[profile]
    if arm=='joint_tail_only':
        modes=[x for x in modes if x[0] in (4,8)]
    cells=[(PRIMARY,k,greedy) for k,greedy in modes]
    if profile=='k8' and arm=='base':
        cells.append((PRIMARY,12,False))
    if arm in CORE:
        cells.extend((SECOND,k,greedy) for k,greedy in modes if k in (4,8))
    return cells


def seed_book(n,k,seed):
    return [(q,slot,seed+4096*slot+q) for q in range(n) for slot in range(k)]


def fixed_work(engine):
    observations=[]
    for repeat in range(3):
        if engine.native.reset_prefix_cache() is not True:
            raise ValueError('Cannot isolate fixed-length timing')
        wanted=seed_book(len(engine.questions),1,PRIMARY+100+repeat)
        prompts=[prompt_record(engine.prompts[q]) for q,_,_ in wanted]
        params=[engine.params(temperature=0.,max_tokens=256,ignore_eos=True,seed=seed)
                for _,_,seed in wanted]
        engine.steps.clear()
        initial=engine.scheduler.num_cumulative_preemption
        start=perf_counter()
        rows=engine.native.generate(prompts,params,use_tqdm=False)
        wall=perf_counter()-start
        tokens=sum(len(r.outputs[0].token_ids) for r in rows)
        diff=engine.scheduler.num_cumulative_preemption-initial
        if diff or tokens!=len(wanted)*256 or len(rows)!=len(wanted):
            raise ValueError('Fixed work benchmark violated the no-recompute/equal-token contract')
        observations.append({'service_wall_s':wall,'generated_tokens':tokens,'preemptions':0,
                             'requests':len(wanted),'max_scheduled':max(engine.steps)})
    return observations


def run(args, *, plan_fn=cells_for,evaluator=ZeroEvaluator):
    if digest(args.dev)!=DEV_SHA or args.out.exists():
        raise ValueError('Only the frozen Dev64 and a fresh run directory are allowed')
    packed=read_json(args.dev)
    questions=packed['dev']
    if set(packed)!={'dev','provenance'} or len(questions)!=64 or len({q['source_row_id'] for q in questions})!=64:
        raise ValueError('Expected isolated Dev64')
    if args.arm=='base':
        if args.certificate or args.exit:
            raise ValueError('Base must be unmodified')
        loading=nullcontext()
    else:
        if args.certificate is None or args.certificate.resolve()!=(args.model/'overlay_manifest.json').resolve():
            raise ValueError('Derived model requires its fixed overlay manifest')
        from turn39_checkpoint_merge import native_checkpoint_overlay
        loading=native_checkpoint_overlay(args.model)
    if (args.arm=='joint') != (args.exit is not None):
        raise ValueError('The Exit forward hook is permitted only for the locked joint component arm')
    args.lora=False
    with loading:
        engine=evaluator(args,questions)
    if args.exit is None:
        # Remove the instance wrapper installed during ZeroEvaluator initialization.
        # Timed static model calls now take the native class method directly.
        del engine.head._get_logits
        if engine.head._get_logits.__func__ is not type(engine.head)._get_logits:
            raise ValueError('Static merge must use the native logit head without an instance override')
    head=engine.deploy({'exit':str(args.exit)} if args.exit else {})
    plan=plan_fn(args.profile,args.arm)
    if not plan:
        raise ValueError('No defined cells for the requested component and profile')
    contract={'dev_sha256':DEV_SHA,'runner_sha256':digest(__file__),'locked_loaded':False,
              'arm':args.arm,'profile':args.profile,'cells':plan,'device':engine.metadata,
              'model_path':str(args.model),'setup_s':engine.setup_s,'warmup_s':engine.warm_s,
              'overlay_manifest_sha256':digest(args.certificate) if args.certificate else None,
              'exit_fp32_hook':args.exit is not None,'enable_lora':False,'exit_checkpoint':head,
              'timing_scope':'Single physical card per profile. LoRA runtime disabled. Overlay is used only in load. '
                             'Free generations timed independently; fixed work ignores EOS and is unscored.'}
    atomic_json(args.out/'contract.json',contract)
    if hasattr(engine,'certainty_sentinel'):
        atomic_json(args.out/'certainty_sentinel.json',engine.certainty_sentinel)
    if args.profile=='k8' and args.arm in ('base','last2') and getattr(args,'do_fixed_work',True):
        atomic_json(args.out/'fixed_work.json',fixed_work(engine))
    receipts={}
    for seed,k,greedy in plan:
        mode=f'greedy_k{k}' if greedy else f'sample_k{k}'
        label=f'seed_{seed}/{mode}'
        atomic_json(args.out/'progress.json',{'status':'RUNNING','cell':label,'finished':list(receipts)})
        value=engine.collect(args.arm,mode,k,greedy,wanted=seed_book(len(questions),k,seed))
        p=args.out/f'{label}.json'
        atomic_json(p,value|{'seed_base':seed})
        if value['preemptions']!=0:
            raise ValueError(f'Nonzero scheduler preemption in {args.arm}/{label}')
        receipts[label]=digest(p)
        print(args.arm,label,value['generated_tokens'],round(value['service_wall_s'],2),'preemptions 0',flush=True)
    fixed=args.out/'fixed_work.json'
    atomic_json(args.out/'summary.json',{'status':'COMPLETE','device':engine.metadata,'arm':args.arm,
                'receipts_sha256':receipts,'contract_sha256':digest(args.out/'contract.json'),
                'fixed_work_sha256':digest(fixed) if fixed.exists() else None})
    atomic_json(args.out/'progress.json',{'status':'COMPLETE','finished':list(receipts)})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('model','dev','out'):
        p.add_argument(f'--{key}',type=Path,required=True)
    p.add_argument('--arm',choices=ARMS,required=True)
    p.add_argument('--profile',choices=('low','k8','k12','all'),required=True)
    p.add_argument('--gpu',type=int,choices=UUIDS,required=True)
    p.add_argument('--certificate',type=Path)
    p.add_argument('--exit',type=Path)
    run(p.parse_args())
