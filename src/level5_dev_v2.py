#!/usr/bin/env python3
"""Level-5 dev continuation with measured KL gates and validated archive reuse."""

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np

from blackbox_factorial import paired
from formal_discovery import atomic_json, digest, read_json
from level5_dev import (DEV_POSITIONS, SCREEN, SUPPORT_KL, TEMPERATURE, TRAIN_POSITIONS,
                        dev_manifest, flatten, runtime, screen_score)
from math_output_controls import (fit_output_ladder, read_support, reasoning_candidates,
                                  select_prefixes)
from math_pilot import freeze


class CalibrationBlocked(ValueError):
    """A teacher failed the preregistered strength or numerical floor gate."""


def as_steering(vectors):
    if any(not isinstance(layer, int) for layer in vectors):
        raise ValueError('Expected residual vectors indexed by layer')
    return {'steering': vectors} if vectors else {}


def require_teacher_gate(*measurements):
    if not measurements or any(not all(point.get(k) is True for k in (
            'eligible','matched','noise_floor_verified')) for point in measurements):
        raise CalibrationBlocked('Teacher must pass the full KL band and measured zero-noise guard')
    return True


def copy_verified_stage(source,dest):
    expected=read_json(source/'summary.json')
    if expected.get('status')!='COMPLETE' or expected['contract_sha256']!=digest(source/'contract.json'):
        raise ValueError(f'Incomplete or modified reuse stage: {source}')
    for name, checksum in expected['receipt_sha256'].items():
        if digest(source/'receipts'/name)!=checksum:
            raise ValueError(f'Modified reuse receipt: {source}/{name}')
    if not dest.exists():
        shutil.copytree(source,dest,ignore=shutil.ignore_patterns('stage.lock','progress.json'))
    if digest(dest/'summary.json')!=digest(source/'summary.json'):
        raise ValueError(f'Reuse destination is from another stage: {dest}')
    return digest(dest/'summary.json')


def check_prefix(engine,panel,prefixes,action,floor):
    from level5_teachers import measured_teacher_kl, teacher_acceptance

    metric=measured_teacher_kl(engine,panel,prefixes,action,temperature=TEMPERATURE)
    return metric | teacher_acceptance(metric['base_to_deep_kl'], target_kl=SUPPORT_KL,noise_floor=floor)


def prepare_candidates(engine,mode,rows,sites,preflight,holdout,out):
    from level5_teachers import (calibrate_teacher, measured_teacher_kl,
                                  multilayer_lora_library, scale_action)

    if mode=='residual':
        vecs,basis=reasoning_candidates(rows,sites)
        atomic_json(out/'direction_basis.json',basis)
        actions={name:as_steering(payload) for name,payload in vecs.items() if payload}
        zero=as_steering({14:np.zeros(engine.feature_dimension,dtype=np.float32)})
    else:
        actions=multilayer_lora_library(engine,seeds=(260501,),sigma=.001)
        zero=scale_action(next(iter(actions.values())),0.)
    # A real zero hook requests a second forward; an empty action uses the fast-path alias.
    support_zero=measured_teacher_kl(engine,'support',preflight,zero,temperature=TEMPERATURE)
    dev_zero=measured_teacher_kl(engine,'dev',holdout,zero,temperature=TEMPERATURE)
    support_floor=support_zero['base_to_deep_kl']
    dev_floor=dev_zero['base_to_deep_kl']
    atomic_json(out/'zero_floor.json',{'shared_zero_operator':mode,'support':support_zero,'dev':dev_zero})
    slow={}
    for name,action in actions.items():
        if mode=='residual' and not name.endswith('_positive'):
            continue
        _, grid=calibrate_teacher(engine,'support',preflight,action,target_kl=SUPPORT_KL,
             temperature=TEMPERATURE,noise_floor=support_floor,expand=True,max_scale=64.)
        slow[name]=grid
        atomic_json(out/'teacher_kl_search.json',slow)
    calibrated, report={}, {}
    for name,action in actions.items():
        source=name if mode=='lora' else name.split('_')[0]+'_positive'
        grid=slow[source]
        candidate=scale_action(action,grid['scale'])
        on_support=check_prefix(engine,'support',preflight,candidate,support_floor)
        on_dev=(check_prefix(engine,'dev',holdout,candidate,dev_floor) if on_support['eligible'] else None)
        eligible=bool(on_support['eligible'] and on_dev and on_dev['eligible'])
        report[name]={'scale':grid['scale'],'support':on_support,'dev':on_dev,'eligible':eligible,
                      'scale_source':source,'scope':'same-norm controls' if mode=='residual' else '12 V projections'}
        if eligible:
            calibrated[name]=candidate
        atomic_json(out/'teacher_kl_calibration.json',report)
    return calibrated,report


def select_teacher(engine,candidates,calibration,shared,dev,out,manifest_sha):
    from level5_rollout import run_stage
    from level5_teachers import save_teacher

    selectable=[name for name in candidates if not name.endswith('_random')]
    if not selectable:
        raise CalibrationBlocked('No teacher passed support and dev matched-prefix KL')
    ranking={}
    for label,action in ({'zero':{}}|candidates).items():
        if action:
            hash_=save_teacher(out/'teachers'/f'{label}.npz',action,
                               provenance={'purpose':'KL-gated dev screen'})
        else:
            hash_='base'
        atomic_json(out/'progress.json',{'status':'RUNNING','stage':'teacher_screen','arm':label})
        stage=run_stage(engine,'dev',dev[:SCREEN],out/'screen'/label,action=action,
                        action_sha256=hash_,manifest_sha256=manifest_sha,stage='second',
                        slots=1,budget=2048,temperature=TEMPERATURE)
        ranking[label]={'action_sha256':hash_,'score':list(screen_score(stage,shared))}
    winner=min(selectable,key=lambda name:(-ranking[name]['score'][0],-ranking[name]['score'][1],name))
    require_teacher_gate(calibration[winner]['support'],calibration[winner]['dev'])
    freeze(out/'teacher_selection.json',{'selected':winner,'screen_size':SCREEN,
          'selection_policy':'eligible non-random teachers only, dev new coverage then correct then fixed name',
          'screen':ranking,'heldout_dev_partition':list(range(SCREEN,64))})
    return winner,ranking[winner]['action_sha256']


def read_reused_psv(engine,source,support_manifest):
    from level5_teachers import fixed_logit_members

    path=source/'psv_policy.json'
    data=read_json(path)
    chosen=data['selected_members']
    if (data['support_manifest_sha256']!=digest(support_manifest) or data['temperature']!=0.
            or data['top_k']!=4 or len(chosen)!=4 or len(set(chosen))!=4):
        raise ValueError('PSV archive does not match the frozen support policy')
    members=fixed_logit_members(engine.model.config.vocab_size)
    return [members[name] for name in chosen],digest(path)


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
    first_hash=copy_verified_stage(args.shared/'base_first',reuse_dir)
    reuse_hashes={'shared':first_hash}
    if args.mode=='lora':
        reuse_hashes['base']=copy_verified_stage(args.reuse_lora/'free/base',out/'free/base')
        reuse_hashes['psv']=digest(args.reuse_lora/'psv_policy.json')
    freeze(out/'driver_contract.json',{'mode':args.mode,'protocol':'L5_teacher_kl_band_v2',
          'dev_sha256':source,'support_sha256':digest(args.support_manifest),'reuse_sha256':reuse_hashes,
          'strength_target':SUPPORT_KL,'relative_tolerance':.25,'minimum_signal_to_zero_floor':50,
          'code_sha256':{name:digest(Path(__file__).with_name(name)) for name in (
            'level5_dev_v2.py','level5_teachers.py','level5_rollout.py','math_output_controls.py','intervention_runtime.py')}})
    rows,sites=read_support(args.support_run,args.support_manifest)
    engine=runtime(args,dev,support)
    shared=run_stage(engine,'dev',dev,reuse_dir,action_sha256='base',stage='shared',manifest_sha256=source)
    atomic_json(out/'progress.json',{'status':'RUNNING','stage':'kl_gate'})
    train_prefixes=select_prefixes(rows,max_positions=TRAIN_POSITIONS,seed=12303)
    preflight=select_prefixes(rows,max_positions=24,seed=12304)
    holdout=select_prefixes(flatten(shared),max_positions=DEV_POSITIONS,seed=12305)
    candidates,calibration=prepare_candidates(engine,args.mode,rows,sites,preflight,holdout,out)
    winner,teacher_sha=select_teacher(engine,candidates,calibration,shared,dev,out,source)
    require_teacher_gate(calibration[winner]['support'],calibration[winner]['dev'])
    atomic_json(out/'progress.json',{'status':'RUNNING','stage':'fit_ladder'})
    policies,fitted=fit_output_ladder(engine,candidates[winner],train_prefixes,holdout,out/'ladder',rank=8,
       provenance={'support_sha256':digest(args.support_manifest),'selected_teacher_sha256':teacher_sha,
                   'dev_manifest_sha256':source})
    hashes={'base':'base','deep':teacher_sha}
    skipped={}
    for name,entry in fitted.items():
        if entry['calibration']['matched']:
            hashes[name]=f'{entry["factors_sha256"]}/{entry["calibration"]["scale"]:.17g}'
        else:
            skipped[name]=entry['calibration']
    if args.mode=='lora':
        policies['psv_greedy'],hashes['psv_greedy']=read_reused_psv(engine,args.reuse_lora,args.support_manifest)
    atomic_json(out/'free_dispatch_gate.json',{'teacher':winner,'teacher_sha256':teacher_sha,
         'support':calibration[winner]['support'],'dev':calibration[winner]['dev'],
         'scheduled':list(hashes),'unmatched_controllers':skipped})
    require_teacher_gate(calibration[winner]['support'],calibration[winner]['dev'])
    outcomes={}
    for name,checksum in hashes.items():
        atomic_json(out/'progress.json',{'status':'RUNNING','stage':'second_batch','arm':name})
        outcomes[name]=run_stage(engine,'dev',dev,out/'free'/name,action=policies[name],
                                 action_sha256=checksum,stage='second',manifest_sha256=source,
                                 temperature=0. if name=='psv_greedy' else TEMPERATURE)
    metrics={name:compare_second(shared,outcomes['base'],receipt) for name,receipt in outcomes.items()}
    audit={}
    for arm,entry in metrics.items():
        audit[arm]={}
        for method in ('normalized_uniform','official_uniform','normalized_certainty'):
            b,a=entry['base'][method],entry['treated'][method]
            audit[arm][method]={'accuracy':paired(a['winner_correct'][SCREEN:],b['winner_correct'][SCREEN:]),
                'coverage':paired(a['coverage'][SCREEN:],b['coverage'][SCREEN:])}
    atomic_json(out/'summary.json',{'status':'COMPLETE','teacher':winner,'teacher_kl':calibration[winner],
                'paired_metrics':metrics,'heldout_dev48_contrasts':audit,'reuse_sha256':reuse_hashes,
                'unmatched_controllers':skipped,'dev_only':True,'dev_screen_rows':list(range(SCREEN))})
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
