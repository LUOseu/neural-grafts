#!/usr/bin/env python3
"""Dense paired-position KL gate before the frozen L5 readout and continuation arms."""

import argparse
import math
from pathlib import Path
import sys

from formal_discovery import atomic_json, digest, read_json
from level5_dev import SUPPORT_KL, TEMPERATURE, TRAIN_POSITIONS, dev_manifest, runtime
from level5_dev_v2 import CalibrationBlocked, copy_verified_stage, read_reused_psv, require_teacher_gate
from level5_teachers import load_teacher, save_teacher, scale_action, teacher_acceptance
from math_output_controls import fit_output_ladder, read_support, select_prefixes
from math_pilot import freeze

POSITIONS_PER_QUESTION=32
MAX_MEASUREMENTS=7


def choose_scale(measure, *, target=.02, limit=MAX_MEASUREMENTS, tolerance=.001, cap=8.):
    """Return the closest measured point; suggestions never count as observations."""
    points={}
    scale=1.
    for _ in range(limit):
        points[scale]=measure(scale)
        measured=points[scale]['base_to_deep_kl']
        if abs(measured-target) <= tolerance:
            break
        below=[x for x,v in points.items() if v['base_to_deep_kl'] < target]
        above=[x for x,v in points.items() if v['base_to_deep_kl'] > target]
        brackets=[(abs(math.log(a/b)),a,b) for a in below for b in above]
        if brackets:
            _,a,b=min(brackets)
            candidate=math.sqrt(a*b)
        else:
            candidate=scale*max(.5,min(2.,math.sqrt(target/max(measured,1e-12))))
        candidate=max(1./cap,min(cap,candidate))
        if candidate in points:
            break
        scale=candidate
    best=min(points,key=lambda x:(abs(points[x]['base_to_deep_kl']-target),x))
    return best,points[best],[{'relative_scale':x}|observation for x,observation in points.items()]


def load_frozen_v4(folder,mode):
    record=read_json(folder/'teacher_fit.json')
    path=folder/'teacher_frozen.npz'
    if record['teacher_sha256']!=digest(path):
        raise ValueError('Frozen V4 teacher factors changed')
    action,metadata=load_teacher(path)
    if mode=='residual':
        if record['teacher']!='l14_positive' or set(action.get('steering',{}))!={14}:
            raise ValueError('Expected the archived l14 positive residual')
    else:
        intended={f'model.layers.{i}.self_attn.v_proj' for i in range(14,26)}
        if set(action.get('lowrank',{}))!=intended or any(delta.scale<=0 or delta.down.shape[0]!=8
                                                         for delta in action['lowrank'].values()):
            raise ValueError('Expected the archived positive 12-layer rank-8 LoRA')
    return action,record['teacher'],digest(path),metadata['provenance']


def gated_teacher(engine,initial,fit,audit,out,provenance):
    from dense_prefix_kl import measure_banks, measured_teacher_kl

    zero_path=out/'zero_floor.json'
    zero=scale_action(initial,0.)
    banks={'fit':fit,'audit':audit}
    if zero_path.exists():
        floor=read_json(zero_path)
    else:
        atomic_json(out/'progress.json',{'status':'RUNNING','stage':'dense_zero_hook'})
        floor=measure_banks(engine,'dev',banks,zero,temperature=TEMPERATURE)
        freeze(zero_path,floor)
    fit_floor=floor['banks']['fit']['base_to_deep_kl']
    audit_floor=floor['banks']['audit']['base_to_deep_kl']
    scale_path=out/'teacher_fit.json'
    frozen_path=out/'teacher_frozen.npz'
    if scale_path.exists():
        fitted=read_json(scale_path)
        if fitted['teacher_sha256']!=digest(frozen_path):
            raise ValueError('V5 calibrated teacher factors changed')
        teacher,_=load_teacher(frozen_path)
    else:
        records=[]
        def measure(scale):
            atomic_json(out/'progress.json',{'status':'RUNNING','stage':'dense_teacher_scale_fit',
                        'trial':len(records)+1,'relative_scale':scale})
            metric=measured_teacher_kl(engine,'dev',fit,scale_action(initial,scale),temperature=TEMPERATURE)
            records.append({'relative_scale':scale}|metric)
            atomic_json(out/'teacher_scale_search.json',records)
            return metric
        factor,point,curve=choose_scale(measure,target=SUPPORT_KL)
        teacher=scale_action(initial,factor)
        checksum=save_teacher(frozen_path,teacher,provenance=provenance | {'relative_v4_scale':factor})
        fitted={'relative_v4_scale':factor,'teacher_sha256':checksum,'curve':curve,
                'fit':point | teacher_acceptance(point['base_to_deep_kl'],target_kl=SUPPORT_KL,noise_floor=fit_floor)}
        freeze(scale_path,fitted)
    require_teacher_gate(fitted['fit'])
    audit_path=out/'teacher_dense_audit.json'
    atomic_json(out/'progress.json',{'status':'RUNNING','stage':'dense_frozen_teacher_audit'})
    if audit_path.exists():
        validated=read_json(audit_path)
        if validated['teacher_sha256']!=fitted['teacher_sha256']:
            raise ValueError('Audit belongs to another teacher')
    else:
        values=measure_banks(engine,'dev',banks,teacher,temperature=TEMPERATURE,diagnostics=True)
        actual_fit,actual_audit=(values['banks'][name] for name in ('fit','audit'))
        validated=values | {'teacher_sha256':fitted['teacher_sha256'],
                   'fit_gate':teacher_acceptance(actual_fit['base_to_deep_kl'],target_kl=SUPPORT_KL,noise_floor=fit_floor),
                   'audit_gate':teacher_acceptance(actual_audit['base_to_deep_kl'],target_kl=SUPPORT_KL,noise_floor=audit_floor)}
        freeze(audit_path,validated)
    require_teacher_gate(validated['fit_gate'],validated['audit_gate'])
    return teacher,fitted,validated


def reassess_frozen(engine,folder,fit,audit,out):
    """Increase position density without tuning the previously audited amplitude."""
    from dense_prefix_kl import measure_banks

    prior=read_json(folder/'teacher_fit.json')
    old_audit=read_json(folder/'teacher_dense_audit.json')
    path=folder/'teacher_frozen.npz'
    if prior['teacher_sha256'] != digest(path) or old_audit['teacher_sha256'] != prior['teacher_sha256']:
        raise ValueError('Prior V5 strength audit does not attest to the frozen teacher')
    teacher,_=load_teacher(path)
    banks={'fit':fit,'audit':audit}
    atomic_json(out/'progress.json',{'status':'RUNNING','stage':'denser_fixed_teacher_zero_hook'})
    floor=measure_banks(engine,'dev',banks,scale_action(teacher,0.),temperature=TEMPERATURE)
    freeze(out/'zero_floor.json',floor)
    atomic_json(out/'progress.json',{'status':'RUNNING','stage':'denser_fixed_teacher_audit'})
    measured=measure_banks(engine,'dev',banks,teacher,temperature=TEMPERATURE,diagnostics=True)
    gates={name+'_gate':teacher_acceptance(values['base_to_deep_kl'],target_kl=SUPPORT_KL,
                    noise_floor=floor['banks'][name]['base_to_deep_kl']) for name,values in measured['banks'].items()}
    validated=measured|gates|{'teacher_sha256':prior['teacher_sha256'],
          'unchanged_v5_relative_scale':prior['relative_v4_scale'],'v5_audit_sha256':digest(folder/'teacher_dense_audit.json')}
    freeze(out/'teacher_dense_audit.json',validated)
    require_teacher_gate(gates['fit_gate'],gates['audit_gate'])
    return teacher,prior,validated



def run(args):
    from level5_dense_banks import partition_dense_prefix_banks
    from level5_rollout import compare_second, run_stage

    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    dev_data=dev_manifest(args.dev_manifest)
    support_data=read_json(args.support_manifest)
    if dev_data['provenance']['parent_formal_split_sha256']!=support_data['provenance']['parent_formal_split_sha256']:
        raise ValueError('Support and dev are not from one frozen study')
    dev=dev_data['dev']
    initial,teacher_name,teacher_sha,metadata=load_frozen_v4(args.reuse_v4,args.mode)
    dev_sha,support_sha=digest(args.dev_manifest),digest(args.support_manifest)
    if metadata.get('support_sha256')!=support_sha or metadata.get('dev_manifest_sha256')!=dev_sha:
        raise ValueError('V4 teacher was fit from another panel')
    provenance={'v4_teacher_sha256':teacher_sha,'support_sha256':support_sha,'dev_manifest_sha256':dev_sha}
    reuse=out/'reused_shared'
    archives={'shared':copy_verified_stage(args.shared/'base_first',reuse)}
    if args.mode=='lora':
        archives['base']=copy_verified_stage(args.reuse_lora/'free/base',out/'free/base')
        archives['psv']=digest(args.reuse_lora/'psv_policy.json')
    fixed_source=getattr(args,'reuse_v5_fixed',None)
    density=getattr(args,'positions_per_question',POSITIONS_PER_QUESTION)
    protocol='L5_denser_frozen_dev_positions_v6' if fixed_source else 'L5_dense_adjacent_dev_positions_v5'
    freeze(out/'driver_contract.json',{'protocol':protocol,'mode':args.mode,
        **provenance,'reuse_sha256':archives,'teacher':teacher_name,'locked_test_opened':False,
        'positions_per_question_per_bank':density,'strength_target':SUPPORT_KL,
        'fixed_teacher_sha256':digest(fixed_source/'teacher_frozen.npz') if fixed_source else None,
        'relative_tolerance':.25,'minimum_signal_to_zero_floor':50,'rrr_support_positions':TRAIN_POSITIONS,
        'code_sha256':{name:digest(Path(__file__).with_name(name)) for name in
                       ('level5_dev_v5.py','level5_rollout.py','level5_dense_banks.py','math_output_controls.py',
                        'dense_prefix_kl.py','output_control_fit.py','intervention_runtime.py')}})
    engine=runtime(args,dev,support_data['support'])
    shared=run_stage(engine,'dev',dev,reuse,action_sha256='base',stage='shared',manifest_sha256=dev_sha)
    fit,audit,bank_meta=partition_dense_prefix_banks(shared,positions_per_question=density)
    freeze(out/'prefix_banks.json',bank_meta | {'shared_receipt_sha256':archives['shared']})
    if fixed_source:
        teacher,fitted,validated=reassess_frozen(engine,fixed_source,fit,audit,out)
    else:
        teacher,fitted,validated=gated_teacher(engine,initial,fit,audit,out,provenance)
    rows,_=read_support(args.support_run,args.support_manifest)
    train=select_prefixes(rows,max_positions=TRAIN_POSITIONS,seed=12303)
    atomic_json(out/'progress.json',{'status':'RUNNING','stage':'support_rrr_and_dense_dev_prefix_validation'})
    policies,controls=fit_output_ladder(engine,teacher,train,fit,out/'ladder',rank=8,audit_prefixes=audit,
        allow_same_audit_questions=True,provenance=provenance|{'selected_teacher_sha256':fitted['teacher_sha256']})
    hashes={'base':'base','deep':fitted['teacher_sha256']}
    skipped={}
    for name,record in controls.items():
        fit_cal,audit_cal=record['calibration'],record['audit_calibration']
        if fit_cal['matched'] and audit_cal['matched']:
            hashes[name]=f'{record["factors_sha256"]}/{fit_cal["scale"]:.17g}'
        else:
            skipped[name]={'fit':fit_cal,'audit':audit_cal}
    if args.mode=='lora':
        policies['psv_greedy'],hashes['psv_greedy']=read_reused_psv(engine,args.reuse_lora,args.support_manifest)
    freeze(out/'free_dispatch_gate.json',{'teacher':teacher_name,'teacher_sha256':fitted['teacher_sha256'],
        'teacher_fit_gate':validated['fit_gate'],'teacher_audit_gate':validated['audit_gate'],
        'scheduled':list(hashes),'unmatched_controllers':skipped})
    require_teacher_gate(validated['fit_gate'],validated['audit_gate'])
    outcomes={}
    for name,checksum in hashes.items():
        atomic_json(out/'progress.json',{'status':'RUNNING','stage':'second_batch','arm':name})
        outcomes[name]=run_stage(engine,'dev',dev,out/'free'/name,action=policies[name],
                                 action_sha256=checksum,stage='second',manifest_sha256=dev_sha,
                                 temperature=0. if name=='psv_greedy' else TEMPERATURE)
    metrics={name:compare_second(shared,outcomes['base'],receipt) for name,receipt in outcomes.items()}
    atomic_json(out/'summary.json',{'status':'COMPLETE','teacher':teacher_name,'teacher_audit_sha256':digest(out/'teacher_dense_audit.json'),
         'paired_metrics':metrics,'reuse_sha256':archives,'unmatched_controllers':skipped,'dev_only':True,
         'scope':'Same realized dev trajectories, adjacent disjoint prefixes. No held-out quality claim.'})
    atomic_json(out/'progress.json',{'status':'COMPLETE','stage':'second_batch'})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('residual','lora'),required=True)
    for name in ('model','checkout','dev-manifest','support-run','support-manifest','out','shared','reuse-v4'):
        parser.add_argument(f'--{name}',type=Path,required=True)
    parser.add_argument('--reuse-lora',type=Path)
    parser.add_argument('--reuse-v5-fixed',type=Path)
    parser.add_argument('--positions-per-question',type=int,choices=(32,64),default=32)
    args=parser.parse_args()
    if args.mode=='lora' and args.reuse_lora is None:
        parser.error('The LoRA role requires archived same-card Base and PSV')
    try:
        run(args)
    except CalibrationBlocked as exc:
        atomic_json(args.out/'progress.json',{'status':'BLOCKED_CALIBRATION','error':str(exc)})
        print(str(exc),file=sys.stderr)
        return 3
    return 0


if __name__=='__main__':
    sys.exit(main())
