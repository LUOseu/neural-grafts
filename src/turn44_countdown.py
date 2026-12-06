#!/usr/bin/env python3
"""GPU2 Countdown Top8 provenance, BF16 merge, and native certainty ballot audit."""

import argparse
import math
from pathlib import Path

import numpy as np

from audit_turn38_countdown import paired_outcomes
from contrastive_spectral import grouped_vote
from formal_discovery import atomic_json, digest, read_json
from math_certainty_vote import loo_standardize
from turn38_zero_preempt_eval import UUIDS
from turn39_checkpoint_merge import file_sha256
from turn39_countdown_eval import MODES
import turn40_countdown_eval as native
from turn40_data import COUNTDOWN_SUPPORT_SHA, load_panel
from turn41_merge import merge_gate
from turn42_eval_audit import DEV_SHAS, bound_checkpoint, countdown_panel
from turn42_merge import MID_FILES, verify_midpoint
from turn42_training_audit import summarize
from turn43_spectrum_audit import read_spectrum
from turn44_core import choose_layers, sparse_overlay


ARM='top8'
LR=.00015
GPU=2
SPECTRUM_SHA='f60abd2e3bbff4e3f538fa86f5a13174ed5d80117de3cd1755d0e128a7e95d8d'


def selection(turn43, support):
    value=read_spectrum(turn43/'countdown/gradient_spectrum','countdown',support)
    if value['spectrum_sha256']!=SPECTRUM_SHA:
        raise ValueError('The archived Turn43 Countdown selection spectrum changed')
    layers,captured=choose_layers(value)
    return {'layers':list(layers),'captured_energy':captured,'spectrum_sha256':SPECTRUM_SHA}


def replay_weighted(rows, k):
    order=sorted(rows,key=lambda x:(x['slot'],x['q']))
    if [(r['slot'],r['q']) for r in order]!=[(slot,q) for slot in range(k) for q in range(64)]:
        raise ValueError('Expected all committed certainty ballots for each native question')
    def field(kname, dtype):
        return np.asarray([r[kname] for r in order],dtype=dtype).reshape(k,64)
    labels=field('answer',object)
    normalized=field('correct',bool)
    official=field('official_correct',bool)
    scores,_=loo_standardize(field('preanswer_certainty',float))
    result=grouped_vote(labels,normalized,scores,beta=.5,cap=2.,scale=1000)
    if result['flips']!=0:
        raise ValueError('The fixed-bank certainty replay changed its canonical winner')
    regraded=[]
    for q,winner in enumerate(result['winner']):
        slots=[j for j in range(k) if winner and labels[j,q]==winner]
        rep=max(slots,key=lambda j:result['weights'][j,q]) if slots else None
        regraded.append(bool(rep is not None and official[rep,q]))
    return {'accuracy_pct_normalized':100.*float(result['wins'].mean()),
            'accuracy_pct_official':100.*float(np.mean(regraded)),'official_correct_by_question':regraded,
            'offline_exact_canonical_winner_flips':result['flips'],'offline_mean_certified_calls':float(result['calls'].mean()),
            'weight_policy':'Fixed beta=.5, cap=2, scale=1000. LOO-question normalization uses only unlabeled committed Triton scores.',
            'official_representative':'Highest-mass native ballot for the winning canonical answer, stable slot tiebreak.'}


def verify_terminal(fit, summary):
    state=summary['terminal_state']
    relative=Path('checkpoints/step_024')
    directory=fit/relative
    manifest=directory/'manifest.json'
    record=read_json(manifest)
    if (state['step']!=24 or state['path']!=str(relative) or digest(manifest)!=state['manifest_sha256']
            or record['step']!=24 or record['contract_sha256']!=summary['contract_sha256']
            or record['step_receipt_sha256']!=summary['receipt_sha256']['step_024.json']
            or set(record['files_sha256'])!=MID_FILES or not state['allocated_gpu_s']>0):
        raise ValueError('Terminal resumable checkpoint changed')
    export=fit/'checkpoints/peft'
    for name,sha in record['files_sha256'].items():
        if file_sha256(directory/name)!=sha:
            raise ValueError(f'Sealed terminal files changed: {name}')
        if name in ('peft/adapter_config.json','peft/adapter_model.safetensors') and file_sha256(export/Path(name).name)!=sha:
            raise ValueError(f'Terminal adapter export differs from resumable checkpoint factors: {name}')
    return state | {'files_sha256':record['files_sha256']}


def prepare(run, turn43, support, model):
    fit=run/'fit'/ARM
    summary=read_json(fit/'summary.json')
    contract=read_json(fit/'contract.json')
    panel=load_panel(support,COUNTDOWN_SUPPORT_SHA,'countdown')
    selected=selection(turn43,support)
    training=summarize(fit,'countdown',ARM,panel,lr=LR)
    if (contract['layers']!=selected['layers'] or contract['layer_spectrum_sha256']!=SPECTRUM_SHA
            or not math.isclose(contract['captured_energy'],selected['captured_energy'])
            or contract['frozen_prefix_blocks']!=min(selected['layers'])
            or not contract['tail_gradient_checkpointing'] or contract['gpu_uuid']!=UUIDS[GPU]):
        raise ValueError('Selected mask or execution differs from the Countdown Top8 recipe')
    refdir=run/'gradient_reference_full'
    refspec=read_spectrum(refdir,'countdown',support)
    ref=read_json(refdir/'gradient_reference.json')
    parity=read_json(fit/'first_step_gradient_parity.json')
    selected_keyset=set(map(str,selected['layers']))
    if (summary['first_step_gradient_parity'] | {'batch_sha256':ref['batch_sha256'],
            'reference_sha256':ref['weights_sha256'],'selected_layers':selected['layers']})!=parity:
        raise ValueError('Training sealed different gradient parity data')
    if (parity['passed'] is not True or not 0.<=parity['relative_l2']<=.04
            or set(parity['layer_relative_l2'])!=selected_keyset
            or any(not 0.<=v<=.08 for v in parity['layer_relative_l2'].values())
            or ref['spectrum_sha256']!=refspec['spectrum_sha256'] or ref['contract_sha256']!=refspec['contract_sha256']
            or contract['gradient_reference_sha256']!=file_sha256(refdir/'gradient_reference.safetensors')
            or ref['weights_sha256']!=contract['gradient_reference_sha256']):
        raise ValueError('Required actual Full-versus-sparse first-gradient parity did not verify')
    midpoint=verify_midpoint(fit,summary,contract,'countdown')
    source={'fit_summary_sha256':digest(fit/'summary.json'),'fit_contract_sha256':digest(fit/'contract.json'),
            'selection':selected,'gradient_parity':parity,'role':'terminal_only','midpoint':midpoint,'training':training}
    if summary['status']!='COMPLETE':
        atomic_json(fit/'merge_gate.json',source | {'status':'BLOCKED_TRAINING','fit_status':summary['status']})
        return 4
    terminal=verify_terminal(fit,summary)
    adapter=fit/'checkpoints/peft'
    for name,sha in summary['checkpoint_sha256'].items():
        if file_sha256(fit/name)!=sha:
            raise ValueError(f'Terminal export public receipt changed: {name}')
    merged=run/'merged'/ARM
    proof=sparse_overlay(model,adapter,merged,tuple(selected['layers']))
    diagnostics=merge_gate(proof['targets'])
    atomic_json(fit/'merge_gate.json',source | diagnostics | {'status':'COMPLETE','rounding_rule':'reporting_only',
                'rounding_target_met':diagnostics['status']=='COMPLETE','terminal_state':terminal,
                'overlay_manifest_sha256':digest(merged/'overlay_manifest.json'),
                'adapter_tensor_sha256':proof['inputs']['adapter_tensor_sha256'],'overlay_published':True})
    return 0


def register(layers):
    if native.DEPTH.setdefault(ARM,layers)!=layers:
        raise ValueError('Changed Countdown Top8 native adapter scope')


def audit(run, dev):
    panel=load_panel(dev,DEV_SHAS['countdown'],'countdown','dev')
    summary,merge=bound_checkpoint(run,ARM)
    register(merge['selection']['layers'])
    fits={ARM:{'fit':summary,'merge':merge}}
    directory=run/'eval'/f'gpu{GPU}'
    bank,effects=countdown_panel(run,directory,(ARM,),fits,GPU,panel)
    for arm,data in bank.items():
        for mode,k,_ in MODES:
            vote=replay_weighted(read_json(directory/arm/f'{mode}.json')['rows'],k)
            data['modes'][mode]['offline_certainty_weighted']=vote
    ids=[q['source_row_id'] for q in panel]
    for mode,_,_ in MODES:
        a=bank[ARM]['modes'][mode]['offline_certainty_weighted']['official_correct_by_question']
        b=bank['base']['modes'][mode]['offline_certainty_weighted']['official_correct_by_question']
        effects[ARM][mode]['offline_certainty_weighted_official']=paired_outcomes(a,b,ids)
    atomic_json(run/'pairs/gpu2/top8/audited_summary.json',
                {'status':'COMPLETE','task':'countdown','gpu':GPU,'gpu_uuid':UUIDS[GPU],'test_used':False,
                 'fits':fits,'arms':bank,'paired_vs_base':effects})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('prepare','measure','audit'))
    for name in ('run','turn43','support','model','dev','out'):
        parser.add_argument(f'--{name}',type=Path)
    parser.add_argument('--arm',choices=('base',ARM))
    args=parser.parse_args()
    if args.phase=='prepare':
        raise SystemExit(prepare(args.run,args.turn43,args.support,args.model))
    if args.phase=='audit':
        audit(args.run,args.dev)
    else:
        gate=read_json(args.run/'fit'/ARM/'merge_gate.json')
        register(gate['selection']['layers'])
        args.gpu_uuid=UUIDS[GPU]
        args.adapter=(args.run/'fit'/ARM/'checkpoints/peft') if args.arm==ARM else None
        args.merged=(args.run/'merged'/ARM) if args.arm==ARM else None
        native.evaluate(args)
