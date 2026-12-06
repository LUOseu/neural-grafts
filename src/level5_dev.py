#!/usr/bin/env python3
"""Frozen L5 two-stage dev preview, with shared prefix bank and local base repeats."""

import argparse
from pathlib import Path
import time

import numpy as np

from blackbox_factorial import paired
from formal_discovery import atomic_json, digest, read_json
from math_output_controls import (fit_output_ladder, read_support, reasoning_candidates,
                                  select_prefixes)
from math_pilot import freeze

TEMPERATURE = .6
SCREEN = 16
SUPPORT_KL = .02
TRAIN_POSITIONS = 2048
DEV_POSITIONS = 256


def dev_manifest(path):
    data = read_json(path)
    if set(data) != {'dev', 'provenance'}:
        raise ValueError('Dev workers require a dev-only export')
    rows = data['dev']
    if len(rows) != 64 or len({row['source_row_id'] for row in rows}) != 64 or any(row['level'] != 5 for row in rows):
        raise ValueError('Expected the frozen 64-question L5 dev panel')
    return data


def runtime(args, dev, support):
    from intervention_runtime import InterventionRuntime
    from level5_rollout import score_callback

    configuration = {'model':str(args.model),'official_checkout':str(args.checkout),'task':'math_pilot',
                     'seed':991823,'max_tokens':2048}
    return InterventionRuntime(configuration,
            {'support':support,'dev':dev,'test':[]},layers=(14,27),
            messages=lambda item:item['messages'],score=score_callback)


def flatten(stage):
    groups=stage['questions']
    return [row for group in groups for row in group]


def screen_score(stage, shared):
    recovered=covered=0
    for q,rows in enumerate(stage['questions']):
        before=any(row['normalized_correct'] for row in shared['questions'][q])
        after=any(row['normalized_correct'] for row in rows)
        recovered+=int(after and not before)
        covered+=int(after)
    return (recovered,covered)


def run_command(args):
    from level5_rollout import compare_second, run_stage
    from level5_teachers import calibrate_teacher, lora_library, save_teacher, scale_action

    data=dev_manifest(args.dev_manifest)
    dev=data['dev']
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    source=digest(args.dev_manifest)
    freeze(out/'driver_contract.json',{'mode':args.mode,'dev_manifest_sha256':source,
            'model_config_sha256':digest(args.model/'config.json'),'temperature':TEMPERATURE,
            'single_ticket_cap':2048,'second_stage_cap':4096,'screen_questions':SCREEN,
            'support_target_kl':SUPPORT_KL,'rrr_support_positions':TRAIN_POSITIONS,
            'rrr_dev_positions':DEV_POSITIONS,'source_sha256':{name:digest(Path(__file__).with_name(name)) for name in (
                'level5_dev.py','level5_rollout.py','level5_teachers.py','math_output_controls.py',
                'intervention_runtime.py','contrastive_runtime.py','math_pilot_data.py','output_control_fit.py')}})
    if args.mode=='shared':
        engine=runtime(args,dev,[])
        run_stage(engine,'dev',dev,out/'base_first',action_sha256='base',stage='shared',manifest_sha256=source)
        atomic_json(out/'progress.json',{'status':'COMPLETE','stage':'shared_base'})
        return
    support_data=read_json(args.support_manifest)
    if support_data['provenance']['parent_formal_split_sha256']!=data['provenance']['parent_formal_split_sha256']:
        raise ValueError('Support and dev are not from one frozen L5 study')
    support=support_data['support']
    train,sites=read_support(args.support_run,args.support_manifest)
    engine=runtime(args,dev,support)
    shared=run_stage(engine,'dev',dev,args.shared/'base_first',action_sha256='base',
                     stage='shared',manifest_sha256=source)
    atomic_json(out/'progress.json',{'status':'RUNNING','stage':'teacher_screen'})
    train_prefix=select_prefixes(train,max_positions=TRAIN_POSITIONS,seed=12303)
    preflight=select_prefixes(train,max_positions=24,seed=12304)
    if args.mode=='residual':
        candidates,basis=reasoning_candidates(train,sites)
        atomic_json(out/'direction_basis.json',basis)
        signs={}
        for layer in (14,27):
            prefix=f'l{layer}'
            _,meta=calibrate_teacher(engine,'support',preflight,candidates[prefix+'_positive'],
                                     target_kl=SUPPORT_KL,temperature=TEMPERATURE)
            factor=meta['scale']
            for mode in ('positive','negative','random'):
                key=prefix+'_'+mode
                candidates[key]=scale_action(candidates[key],factor)
            signs[prefix]=meta
        atomic_json(out/'teacher_kl_calibration.json',signs)
        selectable=[name for name in candidates if name.endswith(('_positive','_negative'))]
    else:
        proposed=lora_library(engine,seeds=(260501,),sigma=.001)
        # Same predeclared layer locations. Use the same magnitude within each signed pair.
        candidates={'zero':{}}
        fitness={}
        for tag,action in proposed.items():
            candidates[tag],meta=calibrate_teacher(engine,'support',preflight,action,
                                                   target_kl=SUPPORT_KL,temperature=TEMPERATURE)
            fitness[tag]=meta
        atomic_json(out/'teacher_kl_calibration.json',fitness)
        selectable=list(proposed)
    rankings={}
    for label,action in candidates.items():
        if not action:
            checksum='base'
        else:
            path=out/'teachers'/f'{label}.npz'
            path.parent.mkdir(parents=True,exist_ok=True)
            save_teacher(path,action,provenance={'purpose':'dev_screen', 'support_sha256':digest(args.support_manifest)})
            checksum=digest(path)
        if not (out/'screen'/label/'summary.json').is_file():
            atomic_json(out/'progress.json',{'status':'RUNNING','stage':'teacher_screen','arm':label})
        receipt=run_stage(engine,'dev',dev[:SCREEN],out/'screen'/label,action=action,action_sha256=checksum,
                          stage='second',manifest_sha256=source,slots=1,budget=2048,temperature=TEMPERATURE)
        rankings[label]={'score':list(screen_score(receipt,shared)), 'action_sha256':checksum}
    winner=min(selectable,key=lambda name:(-rankings[name]['score'][0],-rankings[name]['score'][1],name))
    freeze(out/'teacher_selection.json',{'selected':winner,'screen_size':SCREEN,
              'criterion':'dev first 16, maximize new correct vote after shared base, then accuracy, then fixed lexical tie',
              'heldout_dev_partition':list(range(SCREEN,64)), 'screen':rankings})
    atomic_json(out/'progress.json',{'status':'RUNNING','stage':'fit_ladder'})
    holdout=select_prefixes(flatten(shared),max_positions=DEV_POSITIONS,seed=12305)
    policies, fitted=fit_output_ladder(engine,candidates[winner],train_prefix,holdout,out/'ladder',rank=8,
        provenance={'support_sha256':digest(args.support_manifest),'selected_teacher_sha256':rankings[winner]['action_sha256'],
                    'dev_manifest_sha256':source})
    hashes={'base':'base','deep':rankings[winner]['action_sha256']} | {
        name:f'{entry["factors_sha256"]}/{entry["calibration"]["scale"]:.17g}' for name,entry in fitted.items()}
    if args.mode=='lora':
        from level5_teachers import fixed_logit_members, select_psv

        library=fixed_logit_members(engine.model.config.vocab_size)
        slate, psv=select_psv(engine,library,list(range(16)),k=4,max_tokens=512)
        psv_file=out/'psv_policy.json'
        freeze(psv_file,psv | {'support_manifest_sha256':digest(args.support_manifest)})
        policies['psv_greedy']=slate
        hashes['psv_greedy']=digest(psv_file)
    outcomes={}
    for name,action in policies.items():
        atomic_json(out/'progress.json',{'status':'RUNNING','stage':'second_batch','arm':name})
        outcomes[name]=run_stage(engine,'dev',dev,out/'free'/name,action=action,action_sha256=hashes[name],
                        stage='second',manifest_sha256=source,temperature=0. if name=='psv_greedy' else TEMPERATURE)
    metrics={name:compare_second(shared,outcomes['base'],arm) for name,arm in outcomes.items()}
    controls={name:entry['calibration'] for name,entry in fitted.items()}
    audit48={}
    for arm,entry in metrics.items():
        audit48[arm]={}
        for name in ('normalized_uniform','official_uniform','normalized_certainty'):
            b,m=entry['base'][name],entry['treated'][name]
            audit48[arm][name]={'accuracy':paired(m['winner_correct'][SCREEN:],b['winner_correct'][SCREEN:]),
                                'coverage':paired(m['coverage'][SCREEN:],b['coverage'][SCREEN:])}
    atomic_json(out/'summary.json',{'status':'COMPLETE','teacher':winner, 'paired_metrics':metrics,
        'heldout_dev48_contrasts':audit48,
        'same_card_base_second':True,'shared_base_dir':str(args.shared),'matched_prefix_controls':controls,
        'dev_only':True,'dev_screen_rows':list(range(SCREEN))})
    atomic_json(out/'progress.json',{'status':'COMPLETE','stage':'second_batch'})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('shared','residual','lora'),required=True)
    for name in ('model','checkout','dev-manifest','out'):
        parser.add_argument(f'--{name}',required=True,type=Path)
    for name in ('support-run','support-manifest','shared'):
        parser.add_argument(f'--{name}',type=Path)
    parser.add_argument('--preflight',action='store_true')
    args=parser.parse_args()
    if args.preflight:
        dev_manifest(args.dev_manifest)
        print('LEVEL5_DEV_PREFLIGHT_OK')
        return
    if args.mode!='shared' and not all((args.support_run,args.support_manifest,args.shared)):
        parser.error('Teacher previews require --support-run, --support-manifest and --shared')
    run_command(args)


if __name__=='__main__':
    main()
