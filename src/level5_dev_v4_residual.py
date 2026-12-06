#!/usr/bin/env python3
"""V4 development-only evaluation of a fixed reasoning-mean residual direction."""

import argparse
from pathlib import Path
import sys

import numpy as np

from formal_discovery import atomic_json, digest, read_json
from level5_dev import SUPPORT_KL, TEMPERATURE, TRAIN_POSITIONS, dev_manifest, runtime
from level5_dev_v2 import CalibrationBlocked, as_steering, check_prefix, copy_verified_stage
from level5_dev_v3 import SUPPORT_DIAGNOSTIC_POSITIONS, passes_support_floor, require_final_teacher
from level5_dev_v4 import bank_sha256, partition_prefix_banks
from level5_teachers import (calibrate_teacher, load_teacher, measured_teacher_kl, save_teacher, scale_action)
from math_output_controls import (fit_output_ladder, read_support, reasoning_candidates, select_prefixes)
from math_pilot import freeze


TEACHER='l14_positive'


def initial_residual(rows,sites):
    vectors,basis=reasoning_candidates(rows, {14:sites[14]})
    return as_steering(vectors[TEACHER]),basis


def calibrate_residual(engine,action,support_points,calibration,audit,out,provenance):
    frozen_path=out/'teacher_fit.json'
    audits_path=out/'teacher_audit.json'
    factors=out/'teacher_frozen.npz'
    zero=scale_action(action,0.)
    if frozen_path.is_file():
        frozen=read_json(frozen_path)
        if frozen['teacher_sha256']!=digest(factors):
            raise ValueError('Residual amplitude changed after freeze')
        teacher,_=load_teacher(factors)
    else:
        f=measured_teacher_kl(engine,'dev',calibration,zero,temperature=TEMPERATURE)
        sf=measured_teacher_kl(engine,'support',support_points,zero,temperature=TEMPERATURE)
        teacher,fit=calibrate_teacher(engine,'dev',calibration,action,target_kl=SUPPORT_KL,
                                     noise_floor=f['base_to_deep_kl'],temperature=TEMPERATURE,
                                     expand=True,max_scale=64.)
        support=check_prefix(engine,'support',support_points,teacher,sf['base_to_deep_kl'])
        sha=save_teacher(factors,teacher,provenance=provenance | {'teacher':TEACHER})
        frozen={'teacher':TEACHER,'teacher_sha256':sha,'calibration':fit,'support':support,
                'zero_calibration':f,'zero_support':sf}
        freeze(frozen_path,frozen)
    if frozen['calibration']['eligible'] is not True or not passes_support_floor(frozen['support']):
        raise CalibrationBlocked('The fixed residual did not pass calibration and support signal checks')

    atomic_json(out/'progress.json',{'status':'RUNNING','stage':'same64_new_prefix_teacher_audit'})
    if audits_path.is_file():
        result=read_json(audits_path)
        if result['teacher_sha256']!=frozen['teacher_sha256']:
            raise ValueError('Residual audit belongs to a different frozen teacher')
    else:
        floor=measured_teacher_kl(engine,'dev',audit,zero,temperature=TEMPERATURE)
        metric=check_prefix(engine,'dev',audit,teacher,floor['base_to_deep_kl'])
        result={'teacher_sha256':frozen['teacher_sha256'],'zero_floor':floor,'audit':metric,
                'scope':'Disjoint exact prefixes from the same 64 development questions'}
        freeze(audits_path,result)
    require_final_teacher(frozen['support'],frozen['calibration'],result['audit'])
    return teacher,frozen,result


def run(args):
    from level5_rollout import compare_second, run_stage

    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    data=dev_manifest(args.dev_manifest)
    dev=data['dev']
    support_data=read_json(args.support_manifest)
    if support_data['provenance']['parent_formal_split_sha256']!=data['provenance']['parent_formal_split_sha256']:
        raise ValueError('Support and dev are not from the frozen L5 study')
    source=digest(args.dev_manifest)
    reuse_dir=out/'reused_shared'
    reused=copy_verified_stage(args.shared/'base_first',reuse_dir)
    provenance={'support_sha256':digest(args.support_manifest),'dev_manifest_sha256':source}
    freeze(out/'driver_contract.json',{'protocol':'L5_fixed_L14_all64_exact_prefix_banks_v4','mode':'residual',
           **provenance,'teacher':TEACHER,'shared_receipt_sha256':reused,'strength_target':SUPPORT_KL,
           'split_unit':'exact prefixes within the same 64 dev questions','locked_test_opened':False,
           'code_sha256':{name:digest(Path(__file__).with_name(name)) for name in (
               'level5_dev_v4_residual.py','level5_dev_v4.py','level5_teachers.py','math_output_controls.py',
               'level5_rollout.py','intervention_runtime.py')}})
    rows,sites=read_support(args.support_run,args.support_manifest)
    action,basis=initial_residual(rows,sites)
    atomic_json(out/'direction_basis.json',basis)
    engine=runtime(args,dev,support_data['support'])
    shared=run_stage(engine,'dev',dev,reuse_dir,action_sha256='base',stage='shared',manifest_sha256=source)
    calibration,audit=partition_prefix_banks(shared)
    freeze(out/'prefix_banks.json',{'calibration':{'slots':[0,1],'offset_parity':'even','sha256':bank_sha256(calibration)},
           'audit':{'slots':[2,3],'offset_parity':'odd','sha256':bank_sha256(audit)},
           'positions_per_bank':256,'questions_per_bank':64,'shared_receipt_sha256':reused})
    train=select_prefixes(rows,max_positions=TRAIN_POSITIONS,seed=12303)
    support_points=select_prefixes(rows,max_positions=SUPPORT_DIAGNOSTIC_POSITIONS,seed=12304)
    atomic_json(out/'progress.json',{'status':'RUNNING','stage':'all64_calibration_bank_teacher_fit'})
    teacher,fit,audited=calibrate_residual(engine,action,support_points,calibration,audit,out,provenance)
    atomic_json(out/'progress.json',{'status':'RUNNING','stage':'support_rrr_and_dev_prefix_validation'})
    policies,fitted=fit_output_ladder(engine,teacher,train,calibration,out/'ladder',rank=8,
                    audit_prefixes=audit,allow_same_audit_questions=True,
                    provenance=provenance | {'selected_teacher_sha256':fit['teacher_sha256']})
    hashes={'base':'base','deep':fit['teacher_sha256']}
    skipped={}
    for name,entry in fitted.items():
        first,second=entry['calibration'],entry['audit_calibration']
        if first['matched'] is True and second['matched'] is True:
            hashes[name]=f'{entry["factors_sha256"]}/{first["scale"]:.17g}'
        else:
            skipped[name]={'calibration_bank':first,'audit_bank':second}
    freeze(out/'free_dispatch_gate.json',{'teacher':TEACHER,'teacher_sha256':fit['teacher_sha256'],
           'teacher_calibration_bank':fit['calibration'],'teacher_audit_bank':audited['audit'],
           'support_signal':fit['support'],'scheduled':list(hashes),'unmatched_controllers':skipped})
    require_final_teacher(fit['support'],fit['calibration'],audited['audit'])
    results={}
    for name,sha in hashes.items():
        atomic_json(out/'progress.json',{'status':'RUNNING','stage':'second_batch','arm':name})
        results[name]=run_stage(engine,'dev',dev,out/'free'/name,action=policies[name],
                             action_sha256=sha,stage='second',manifest_sha256=source,temperature=TEMPERATURE)
    metrics={name:compare_second(shared,results['base'],receipt) for name,receipt in results.items()}
    atomic_json(out/'summary.json',{'status':'COMPLETE','teacher':TEACHER,
          'teacher_calibration_bank':fit['calibration'],'teacher_audit_bank':audited['audit'],
          'paired_metrics':metrics,'support_signal':fit['support'],'unmatched_controllers':skipped,
          'scope':'Same-question exact-prefix development audit; no held-out dev accuracy claim'})
    atomic_json(out/'progress.json',{'status':'COMPLETE','stage':'second_batch'})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('residual',),default='residual')
    for name in ('model','checkout','dev-manifest','support-manifest','support-run','shared','out'):
        parser.add_argument(f'--{name}',type=Path,required=True)
    args=parser.parse_args()
    try:
        run(args)
    except CalibrationBlocked as exc:
        atomic_json(args.out/'progress.json',{'status':'BLOCKED_CALIBRATION','error':str(exc)})
        print(str(exc),file=sys.stderr)
        return 3
    return 0


if __name__=='__main__':
    sys.exit(main())
