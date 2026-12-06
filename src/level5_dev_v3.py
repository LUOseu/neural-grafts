#!/usr/bin/env python3
"""Level 5 dev recovery with disjoint calibration and fixed-prefix audit panels."""

import argparse
from pathlib import Path
import sys

import numpy as np

from blackbox_factorial import paired
from formal_discovery import atomic_json, digest, read_json
from level5_dev import SCREEN, SUPPORT_KL, TEMPERATURE, TRAIN_POSITIONS, dev_manifest, flatten, runtime
from level5_dev_v2 import (CalibrationBlocked, as_steering, check_prefix, copy_verified_stage,
                          read_reused_psv, require_teacher_gate)
from math_output_controls import fit_output_ladder, read_support, reasoning_candidates, select_prefixes
from math_pilot import freeze


FIT_POSITIONS = 128
AUDIT_POSITIONS = 192
SUPPORT_DIAGNOSTIC_POSITIONS = 48


def partition_prefixes(shared):
    rows = flatten(shared)
    calibrate = select_prefixes([r for r in rows if r['q'] < SCREEN], FIT_POSITIONS, seed=12306)
    audit = select_prefixes([r for r in rows if r['q'] >= SCREEN], AUDIT_POSITIONS, seed=12307)
    if {q for q, _, _ in calibrate} != set(range(SCREEN)) or {q for q, _, _ in audit} != set(range(SCREEN, 64)):
        raise CalibrationBlocked('Fixed prefixes do not cover every frozen calibration and validation question')
    return calibrate, audit


def passes_support_floor(point):
    return point.get('noise_floor_verified') is True and point.get('noise_pass') is True


def choose_frozen_teacher(results):
    """First matching positive teacher, then negative; ties use the earlier layer."""
    available = [name for name, row in results.items() if not name.endswith('_random')
                 and row['dev16'].get('eligible') is True and row['dev16'].get('noise_floor_verified') is True
                 and passes_support_floor(row['support'])]
    if not available:
        raise CalibrationBlocked('No teacher passed calibration and support signal checks before the independent audit')
    return min(available, key=lambda name: (not name.endswith('_positive'), name))


def require_final_teacher(support, dev16, dev48):
    if not passes_support_floor(support):
        raise CalibrationBlocked('Teacher does not pass the support repeat-noise guard')
    return require_teacher_gate(dev16, dev48)


def freeze_teacher(engine, mode, rows, sites, support_points, calibration_points, out, provenance):
    from level5_teachers import (calibrate_teacher, load_teacher, measured_teacher_kl, multilayer_lora_library,
                                 save_teacher, scale_action)

    selection_path = out/'teacher_selection.json'
    measurements = out/'teacher_kl_calibration.json'
    teacher_path = out/'teacher_frozen.npz'
    if selection_path.is_file():
        selection = read_json(selection_path)
        if digest(measurements) != selection['measurements_sha256'] or digest(teacher_path) != selection['teacher_sha256']:
            raise ValueError('Frozen teacher or calibrated measurements changed')
        action, _ = load_teacher(teacher_path)
        return action, selection

    if mode == 'residual':
        vectors, basis = reasoning_candidates(rows,sites)
        atomic_json(out/'direction_basis.json',basis)
        actions = {name:as_steering(values) for name,values in vectors.items() if values}
        zero = as_steering({14:np.zeros(engine.feature_dimension,dtype=np.float32)})
    else:
        actions = multilayer_lora_library(engine,seeds=(260501,),sigma=.001)
        zero = scale_action(next(iter(actions.values())),0.)
    zero16 = measured_teacher_kl(engine,'dev',calibration_points,zero,temperature=TEMPERATURE)
    zero_support = measured_teacher_kl(engine,'support',support_points,zero,temperature=TEMPERATURE)
    atomic_json(out/'zero_floor.json',{'operator':mode,'dev16':zero16,'support':zero_support})
    results, scaled = {}, {}
    for name in sorted(actions,key=lambda name:(not name.endswith('_positive'),name)):
        if name.endswith('_random'):
            continue
        atomic_json(out/'progress.json',{'status':'RUNNING','stage':'dev16_strength_fit','arm':name})
        candidate, fit = calibrate_teacher(engine,'dev',calibration_points,actions[name],target_kl=SUPPORT_KL,
            noise_floor=zero16['base_to_deep_kl'],expand=True,max_scale=64.)
        support = (check_prefix(engine,'support',support_points,candidate,zero_support['base_to_deep_kl'])
                   if fit['eligible'] else {})
        results[name] = {'dev16':fit,'support':support,
                         'projection_count':len(candidate.get('lowrank',{}))}
        scaled[name] = candidate
        atomic_json(measurements,results)
        if fit['eligible'] and passes_support_floor(support):
            # The fixed preference order is checked without loading any audit logits or outcomes.
            break
    chosen = choose_frozen_teacher(results)
    checksum = save_teacher(teacher_path,scaled[chosen],provenance=provenance |
                            {'purpose':'label-free dev16 strength freeze','teacher':chosen})
    selection = {'selected':chosen,'teacher_sha256':checksum,'measurements_sha256':digest(measurements),
                 'support':results[chosen]['support'],'dev16':results[chosen]['dev16'],
                 'amplitude_fit_rows':list(range(SCREEN)), 'amplitude_validation_rows':list(range(SCREEN,64)),
                 'selection_rule':'first eligible positive, then negative, earlier layer first; no generation labels'}
    freeze(selection_path,selection)
    return scaled[chosen], selection


def audit_teacher(engine,mode,teacher,selection,prefixes,out):
    from level5_teachers import measured_teacher_kl, scale_action

    path=out/'teacher_dev48_audit.json'
    if path.is_file():
        audit=read_json(path)
        if audit['teacher_sha256'] != selection['teacher_sha256']:
            raise ValueError('Independent prefix audit belongs to another teacher')
    else:
        zero=(as_steering({14:np.zeros(engine.feature_dimension,dtype=np.float32)}) if mode=='residual'
              else scale_action(teacher,0.))
        floor=measured_teacher_kl(engine,'dev',prefixes,zero,temperature=TEMPERATURE)
        metric=check_prefix(engine,'dev',prefixes,teacher,floor['base_to_deep_kl'])
        audit={'teacher_sha256':selection['teacher_sha256'],'zero_floor':floor,'dev48':metric,
               'scope':'Held out from v3 amplitude fit; v2 aggregate results informed redesign'}
        freeze(path,audit)
    require_final_teacher(selection['support'],selection['dev16'],audit['dev48'])
    return audit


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
    reuse_hashes={'shared':copy_verified_stage(args.shared/'base_first',reuse_dir)}
    if args.mode=='lora':
        reuse_hashes['base']=copy_verified_stage(args.reuse_lora/'free/base',out/'free/base')
        reuse_hashes['psv']=digest(args.reuse_lora/'psv_policy.json')
    freeze(out/'driver_contract.json',{'mode':args.mode,'protocol':'L5_teacher_dev16_dev48_v3',
          'dev_sha256':source,'support_sha256':digest(args.support_manifest),'reuse_sha256':reuse_hashes,
          'strength_target':SUPPORT_KL,'relative_tolerance':.25,'minimum_signal_to_zero_floor':50,
          'fit_positions':FIT_POSITIONS,'independent_validation_positions':AUDIT_POSITIONS,
          'support_diagnostic_positions':SUPPORT_DIAGNOSTIC_POSITIONS,
          'code_sha256':{name:digest(Path(__file__).with_name(name)) for name in (
            'level5_dev_v3.py','level5_dev.py','level5_dev_v2.py','level5_teachers.py','level5_rollout.py',
            'math_output_controls.py','intervention_runtime.py')}})
    rows,sites=read_support(args.support_run,args.support_manifest)
    engine=runtime(args,dev,support)
    shared=run_stage(engine,'dev',dev,reuse_dir,action_sha256='base',stage='shared',manifest_sha256=source)
    dev16,dev48=partition_prefixes(shared)
    train_prefixes=select_prefixes(rows,max_positions=TRAIN_POSITIONS,seed=12303)
    support_diagnostic=select_prefixes(rows,max_positions=SUPPORT_DIAGNOSTIC_POSITIONS,seed=12304)
    provenance={'support_sha256':digest(args.support_manifest),'dev_manifest_sha256':source}
    teacher,selection=freeze_teacher(engine,args.mode,rows,sites,support_diagnostic,dev16,out,provenance)
    atomic_json(out/'progress.json',{'status':'RUNNING','stage':'independent_dev48_teacher_gate','teacher':selection['selected']})
    audit=audit_teacher(engine,args.mode,teacher,selection,dev48,out)
    atomic_json(out/'progress.json',{'status':'RUNNING','stage':'fit_output_ladder','teacher':selection['selected']})
    policies,fitted=fit_output_ladder(engine,teacher,train_prefixes,dev16,out/'ladder',rank=8,audit_prefixes=dev48,
        provenance=provenance | {'selected_teacher_sha256':selection['teacher_sha256']})

    hashes={'base':'base','deep':selection['teacher_sha256']}
    skipped={}
    for name,entry in fitted.items():
        fit, independent=entry['calibration'],entry['audit_calibration']
        if fit['matched'] is True and independent['matched'] is True:
            hashes[name]=f'{entry["factors_sha256"]}/{fit["scale"]:.17g}'
        else:
            skipped[name]={'dev16':fit,'dev48':independent}
    if args.mode=='lora':
        policies['psv_greedy'],hashes['psv_greedy']=read_reused_psv(engine,args.reuse_lora,args.support_manifest)
    freeze(out/'free_dispatch_gate.json',{'teacher':selection['selected'],'teacher_sha256':selection['teacher_sha256'],
           'teacher_dev16':selection['dev16'],'teacher_dev48':audit['dev48'],'support_snr':selection['support'],
           'scheduled':list(hashes),'unmatched_controllers':skipped})
    # The candidate and its matched audit are frozen before any new free continuation.
    require_final_teacher(selection['support'],selection['dev16'],audit['dev48'])
    outcomes={}
    for name,checksum in hashes.items():
        atomic_json(out/'progress.json',{'status':'RUNNING','stage':'second_batch','arm':name})
        outcomes[name]=run_stage(engine,'dev',dev,out/'free'/name,action=policies[name],
                                 action_sha256=checksum,stage='second',manifest_sha256=source,
                                 temperature=0. if name=='psv_greedy' else TEMPERATURE)
    metrics={name:compare_second(shared,outcomes['base'],receipt) for name,receipt in outcomes.items()}
    contrasts={}
    for arm,entry in metrics.items():
        contrasts[arm]={}
        for method in ('normalized_uniform','official_uniform','normalized_certainty'):
            b,a=entry['base'][method],entry['treated'][method]
            contrasts[arm][method]={'accuracy':paired(a['winner_correct'][SCREEN:],b['winner_correct'][SCREEN:]),
                                    'coverage':paired(a['coverage'][SCREEN:],b['coverage'][SCREEN:])}
    atomic_json(out/'summary.json',{'status':'COMPLETE','teacher':selection['selected'],
                'teacher_dev16':selection['dev16'],'teacher_dev48':audit['dev48'],'support_snr':selection['support'],
                'paired_metrics':metrics,'heldout_dev48_contrasts':contrasts,'reuse_sha256':reuse_hashes,
                'unmatched_controllers':skipped,'dev_only':True,'dev_amplitude_fit_rows':list(range(SCREEN))})
    atomic_json(out/'progress.json',{'status':'COMPLETE','stage':'second_batch'})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('residual','lora'),required=True)
    for key in ('model','checkout','dev-manifest','support-manifest','support-run','shared','out'):
        parser.add_argument(f'--{key}',type=Path,required=True)
    parser.add_argument('--reuse-lora',type=Path)
    args=parser.parse_args()
    if args.mode=='lora' and args.reuse_lora is None:
        parser.error('LoRA recovery requires its archived same-GPU Base and PSV controls')
    try:
        run(args)
    except CalibrationBlocked as exc:
        atomic_json(args.out/'progress.json',{'status':'BLOCKED_CALIBRATION','error':str(exc)})
        print(str(exc),file=sys.stderr)
        return 3
    return 0


if __name__=='__main__':
    sys.exit(main())
