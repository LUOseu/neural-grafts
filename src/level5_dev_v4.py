#!/usr/bin/env python3
"""All-64 development amplitude fit with independently selected exact prefixes."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from formal_discovery import atomic_json, digest, read_json
from level5_dev import SUPPORT_KL, TEMPERATURE, TRAIN_POSITIONS, dev_manifest, runtime
from level5_dev_v2 import CalibrationBlocked, check_prefix, copy_verified_stage, read_reused_psv
from level5_dev_v3 import SUPPORT_DIAGNOSTIC_POSITIONS, passes_support_floor, require_final_teacher
from level5_teachers import calibrate_teacher, load_teacher, measured_teacher_kl, save_teacher, scale_action
from math_output_controls import check_prefix_split, fit_output_ladder, read_support, select_prefixes
from math_pilot import freeze


SEED = 600417
TEACHER = 'l14-25_s260501_positive'
BANKS = {'calibration': ((0, 1), 0), 'audit': ((2, 3), 1)}


def bank_signatures(bank):
    return {(int(q), tuple(token_ids[:position])) for q,token_ids,positions in bank for position in positions}


def bank_sha256(bank):
    signatures = sorted(bank_signatures(bank))
    return hashlib.sha256(json.dumps(signatures,separators=(',',':')).encode()).hexdigest()


def partition_prefix_banks(shared):
    groups=shared['questions']
    if len(groups)!=64:
        raise ValueError('Expected 64 frozen development questions')
    banks={name:[] for name in BANKS}
    for q,group in enumerate(groups):
        by_slot={row['member']:row for row in group if row['q']==q}
        if len(group)!=4 or set(by_slot)!={0,1,2,3}:
            raise ValueError(f'Incomplete frozen draw slots for question {q}')
        for name,(slots,parity) in BANKS.items():
            used=set()
            for slot in slots:
                row = by_slot[slot]
                ids = row['token_ids']
                marker = row['outcomes']['2048']['pre_boxed_step']
                bound = min(len(ids),marker) if marker is not None else len(ids)
                positions=[p for p in range(1,bound+1) if p%2==parity and tuple(ids[:p]) not in used]
                if len(positions)<2:
                    raise CalibrationBlocked(f'Too few frozen {name} prefixes at question {q}, slot {slot}')
                midpoint = len(positions)//2
                rng = np.random.default_rng(np.random.SeedSequence((SEED,q,slot)))
                offsets = [int(rng.choice(positions[:midpoint])), int(rng.choice(positions[midpoint:]))]
                used.update(tuple(ids[:p]) for p in offsets)
                banks[name].append((q,ids,offsets))
    a,b=banks['calibration'],banks['audit']
    check_prefix_split(a,b,allow_same_questions=True)
    if len(bank_signatures(a))!=256 or len(bank_signatures(b))!=256:
        raise ValueError('Each frozen prefix bank must have 256 unique positions')
    return a,b


def load_parent_teacher(root,support_manifest,dev_manifest):
    selection=read_json(root/'teacher_selection.json')
    path=root/'teacher_frozen.npz'
    if selection['selected']!=TEACHER or selection['teacher_sha256']!=digest(path):
        raise ValueError('Expected the exact archived positive V3 L1 teacher')
    action, metadata=load_teacher(path)
    provenance=metadata['provenance']
    intended={f'model.layers.{i}.self_attn.v_proj' for i in range(14,26)}
    if (provenance['support_sha256']!=digest(support_manifest) or
            provenance['dev_manifest_sha256']!=digest(dev_manifest) or
            set(action.get('lowrank',{}))!=intended or
            any(delta.down.shape[0]!=8 or delta.scale<=0 for delta in action['lowrank'].values())):
        raise ValueError('Archived L1 factors do not match the frozen dataset or architecture')
    v3=selection['dev16']['scale']
    if not np.isfinite(v3) or not 0<v3<=64.:
        raise ValueError('Invalid archived amplitude')
    return action, digest(path), v3


def calibrate_v4(engine,action,prior_scale,support_points,calibration_points,audit_points,out,provenance):
    fit_path=out/'teacher_fit.json'
    teacher_path=out/'teacher_frozen.npz'
    audit_path=out/'teacher_audit.json'
    zero=scale_action(action,0.)
    if fit_path.is_file():
        frozen=read_json(fit_path)
        if frozen['teacher_sha256']!=digest(teacher_path):
            raise ValueError('V4 teacher changed after amplitude freeze')
        teacher,_=load_teacher(teacher_path)
    else:
        base16=measured_teacher_kl(engine,'dev',calibration_points,zero,temperature=TEMPERATURE)
        atomic_json(out/'progress.json',{'status':'RUNNING','stage':'all64_calibration_bank_teacher_fit'})
        # Reuse the exact V3 factors. A relative factor of 1 is their archived amplitude.
        cap=64./prior_scale
        grid=tuple(x for x in (.25,.5,1.,2.,4.) if x<=cap)
        teacher,fit=calibrate_teacher(engine,'dev',calibration_points,action,target_kl=SUPPORT_KL,
                    noise_floor=base16['base_to_deep_kl'],expand=True,max_scale=cap,scales=grid,
                    temperature=TEMPERATURE)
        base_support=measured_teacher_kl(engine,'support',support_points,zero,temperature=TEMPERATURE)
        diagnostic=check_prefix(engine,'support',support_points,teacher,base_support['base_to_deep_kl'])
        checksum=save_teacher(teacher_path,teacher,provenance=provenance |
                             {'relative_amplitude':fit['scale'],'v3_amplitude':prior_scale})
        frozen={'teacher':TEACHER,'teacher_sha256':checksum,'calibration':fit,
                'support':diagnostic,'v3_amplitude':prior_scale,'nominal_absolute_amplitude':fit['scale']*prior_scale,
                'zero_calibration':base16,'zero_support':base_support,
                'bounds':'strict 0.015 to 0.025; KL >50 times zero repeat floor'}
        freeze(fit_path,frozen)
    if frozen['calibration']['eligible'] is not True or not passes_support_floor(frozen['support']):
        raise CalibrationBlocked('The fixed teacher failed the all-64 calibration bank or support-noise guard')

    atomic_json(out/'progress.json',{'status':'RUNNING','stage':'same64_new_prefix_teacher_audit'})
    if audit_path.is_file():
        audit=read_json(audit_path)
        if audit['teacher_sha256']!=frozen['teacher_sha256']:
            raise ValueError('Audit is from another frozen amplitude')
    else:
        floor=measured_teacher_kl(engine,'dev',audit_points,zero,temperature=TEMPERATURE)
        metric=check_prefix(engine,'dev',audit_points,teacher,floor['base_to_deep_kl'])
        audit={'teacher_sha256':frozen['teacher_sha256'],'zero_floor':floor,'audit':metric,
               'scope':'Disjoint exact prefixes from the same 64 development questions. No held-out questions.'}
        freeze(audit_path,audit)
    require_final_teacher(frozen['support'],frozen['calibration'],audit['audit'])
    return teacher,frozen,audit


def run(args):
    from level5_rollout import compare_second, run_stage

    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    data=dev_manifest(args.dev_manifest)
    dev=data['dev']
    support_data=read_json(args.support_manifest)
    if support_data['provenance']['parent_formal_split_sha256']!=data['provenance']['parent_formal_split_sha256']:
        raise ValueError('Support and dev are not from the frozen L5 study')
    support=support_data['support']
    source=digest(args.dev_manifest)
    reuse_dir=out/'reused_shared'
    reuse={'shared':copy_verified_stage(args.shared/'base_first',reuse_dir),
           'base':copy_verified_stage(args.reuse_lora/'free/base',out/'free/base'),
           'psv':digest(args.reuse_lora/'psv_policy.json')}
    initial,parent_sha,v3_amplitude=load_parent_teacher(args.reuse_v3,args.support_manifest,args.dev_manifest)
    provenance={'support_sha256':digest(args.support_manifest),'dev_manifest_sha256':source,
                'v3_teacher_sha256':parent_sha}
    freeze(out/'driver_contract.json',{'protocol':'L5_fixed_L1_all64_exact_prefix_banks_v4','mode':'lora',
          **provenance,'reuse_sha256':reuse,'strength_target':SUPPORT_KL,'relative_tolerance':.25,
          'minimum_signal_to_zero_floor':50,'seed':SEED,'positions_per_bank':256,
          'split_unit':'exact prefixes within the same 64 dev questions','locked_test_opened':False,
          'code_sha256':{name:digest(Path(__file__).with_name(name)) for name in (
              'level5_dev_v4.py','level5_dev_v3.py','level5_dev_v2.py','level5_teachers.py','math_output_controls.py',
              'level5_rollout.py','intervention_runtime.py')}})
    rows,_=read_support(args.support_run,args.support_manifest)
    engine=runtime(args,dev,support)
    shared=run_stage(engine,'dev',dev,reuse_dir,action_sha256='base',stage='shared',manifest_sha256=source)
    calibration,audit=partition_prefix_banks(shared)
    freeze(out/'prefix_banks.json',{'seed':SEED,'n_questions_each':64,
           'calibration':{'positions':256,'slots':[0,1],'offset_parity':'even','sha256':bank_sha256(calibration)},
           'audit':{'positions':256,'slots':[2,3],'offset_parity':'odd','sha256':bank_sha256(audit)},
           'scope':'Same questions; disjoint exact prefixes, selected without answer/quality labels',
           'shared_receipt_sha256':reuse['shared']})
    train=select_prefixes(rows,max_positions=TRAIN_POSITIONS,seed=12303)
    support_points=select_prefixes(rows,max_positions=SUPPORT_DIAGNOSTIC_POSITIONS,seed=12304)
    teacher,fit,audited=calibrate_v4(engine,initial,v3_amplitude,support_points,calibration,audit,out,provenance)
    atomic_json(out/'progress.json',{'status':'RUNNING','stage':'support_rrr_and_dev_prefix_validation'})
    policies,fitted=fit_output_ladder(engine,teacher,train,calibration,out/'ladder',rank=8,
                      audit_prefixes=audit,allow_same_audit_questions=True,
                      provenance=provenance | {'selected_teacher_sha256':fit['teacher_sha256']})

    hashes={'base':'base','deep':fit['teacher_sha256']}
    skipped={}
    for name,entry in fitted.items():
        calibration_metric, independent=entry['calibration'],entry['audit_calibration']
        if calibration_metric['matched'] is True and independent['matched'] is True:
            hashes[name]=f'{entry["factors_sha256"]}/{calibration_metric["scale"]:.17g}'
        else:
            skipped[name]={'calibration_bank':calibration_metric,'audit_bank':independent}
    policies['psv_greedy'],hashes['psv_greedy']=read_reused_psv(engine,args.reuse_lora,args.support_manifest)
    freeze(out/'free_dispatch_gate.json',{'teacher':TEACHER,'teacher_sha256':fit['teacher_sha256'],
           'teacher_calibration_bank':fit['calibration'],'teacher_audit_bank':audited['audit'],
           'support_snr':fit['support'],'scheduled':list(hashes),'unmatched_controllers':skipped})
    require_final_teacher(fit['support'],fit['calibration'],audited['audit'])
    outcomes={}
    for name,checksum in hashes.items():
        atomic_json(out/'progress.json',{'status':'RUNNING','stage':'second_batch','arm':name})
        outcomes[name]=run_stage(engine,'dev',dev,out/'free'/name,action=policies[name],
                                 action_sha256=checksum,stage='second',manifest_sha256=source,
                                 temperature=0. if name=='psv_greedy' else TEMPERATURE)
    metrics={name:compare_second(shared,outcomes['base'],receipt) for name,receipt in outcomes.items()}
    atomic_json(out/'summary.json',{'status':'COMPLETE','teacher':TEACHER,
                'teacher_calibration_bank':fit['calibration'],'teacher_audit_bank':audited['audit'],
                'support_snr':fit['support'],'paired_metrics':metrics,'reuse_sha256':reuse,
                'unmatched_controllers':skipped,'dev_only':True,
                'validation_scope':'Same-question exact-prefix development audit; no held-out dev accuracy claim'})
    atomic_json(out/'progress.json',{'status':'COMPLETE','stage':'second_batch'})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('lora',),default='lora')
    for key in ('model','checkout','dev-manifest','support-manifest','support-run','shared','reuse-lora','reuse-v3','out'):
        parser.add_argument(f'--{key}',type=Path,required=True)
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
