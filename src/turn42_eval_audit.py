#!/usr/bin/env python3
"""Seal Turn42 same-device, paired Dev64 evidence independently of training."""

import argparse
from pathlib import Path

from audit_turn38_countdown import paired_outcomes
from audit_turn40_countdown import read_eval as read_countdown
from blackbox_factorial import paired
from formal_discovery import atomic_json, digest, read_json
from turn37_data import DEV_SHA as MATH_DEV_SHA
from turn38_zero_preempt_eval import UUIDS
from turn39_countdown import DEV_SHA as COUNTDOWN_DEV_SHA
from turn39_countdown_eval import MODES
from turn39_math_audit import cluster_seeds
from turn39_merged_eval import PRIMARY, SECOND
from turn40_countdown_data import judges
from turn40_data import load_panel
from turn40_math_audit import validation_receipt
from turn42_math_eval import cells
from turn42_merge import ARMS


PAIR_GPUS = {'countdown':{'last2':0,'last4':1,'full':1},
             'math':{'last2':0,'last4':2,'full':3}}
DEV_SHAS = {'countdown':COUNTDOWN_DEV_SHA,'math':MATH_DEV_SHA}
TERMINAL = {'COMPLETE','SKIPPED_INCOMPLETE_FIT','FAILED_FIT','FAILED_EVAL'}
COUNTDOWN_CONFIG = ('gpu_uuid','vllm','engine','effective_max_sequences','cap','seed',
                    'native_config','telemetry','scheduler_gpu_blocks','model_sha256','tokenizer_sha256')


def bound_checkpoint(run, arm):
    fit = run/'fit'/arm
    path = fit/'summary.json'
    summary = read_json(path)
    gate = read_json(fit/'merge_gate.json')
    manifest = run/'merged'/arm/'overlay_manifest.json'
    if (summary['status']!='COMPLETE' or gate['status']!='COMPLETE' or gate['role']!='terminal_only'
            or gate['rounding_rule']!='reporting_only' or gate['fit_summary_sha256']!=digest(path)
            or gate['overlay_manifest_sha256']!=digest(manifest)
            or gate['adapter_tensor_sha256']!=summary['checkpoint_sha256']['checkpoints/peft/adapter_model.safetensors']):
        raise ValueError(f'An inadmissible weight overlay entered the Turn42 Dev64 panel: {arm}')
    return summary, {k:v for k,v in gate.items() if k!='per_tensor'}


def math_panel(run, directory, arms, fits, gpu):
    bank = {arm:validation_receipt(directory/arm,'turn42',arm,cells) for arm in ('base',*arms)}
    base = bank['base']
    for arm,data in bank.items():
        want = fits[arm]['merge']['overlay_manifest_sha256'] if arm!='base' else None
        if (data['device']!=base['device'] or data['device']['gpu_uuid']!=UUIDS[gpu]
                or data['overlay_manifest_sha256']!=want):
            raise ValueError('MATH pair changed physical GPU, native engine contract or sealed overlay')
    ref = base['metrics']
    pairs = {}
    for arm in arms:
        metrics = bank[arm]['metrics']
        outcome = {cell:paired(row['correctness'],ref[cell]['correctness']) for cell,row in metrics.items()}
        for k in (4,8):
            names = [f'seed_{seed}/sample_k{k}' for seed in (PRIMARY, SECOND)]
            outcome[f'k{k}_both_seeds'] = cluster_seeds([metrics[n]['correctness'] for n in names],
                                                       [ref[n]['correctness'] for n in names])
            anchor = ref[f'seed_{PRIMARY}/sample_k12']
            tested = metrics[names[0]]
            outcome[f'k{k}_primary_vs_same_card_base_k12'] = paired(tested['correctness'],anchor['correctness']) | {
                'same_card_inference_wall_saving':1-tested['wall_s']/anchor['wall_s']}
        pairs[arm] = outcome
    return bank,pairs


def countdown_panel(run, directory, arms, fits, gpu, dev):
    grade = judges()[1]
    bank = {arm:read_countdown(run,arm,dev,grade,{'summary':fits[arm]['fit']} if arm!='base' else None,
                             gpu_uuid=UUIDS[gpu],eval_folder=directory/arm) for arm in ('base',*arms)}
    expected = {k:bank['base']['contract'][k] for k in COUNTDOWN_CONFIG}
    for arm,data in bank.items():
        if any(data['contract'][key]!=value for key,value in expected.items()):
            raise ValueError('Countdown pair changed physical card or native engine operating condition')
        sentinel = data['contract']['certainty_sentinel']
        data['certainty_timing_parity'] = sentinel['tickets']==sentinel['same_token_ids']
        data['same_pass_overhead_fraction'] = (sentinel['observed_service_s']/sentinel['plain_service_s']-1
            if data['certainty_timing_parity'] else None)
    ids = [row['source_row_id'] for row in dev]
    base = bank['base']['modes']
    keys = ('official_verified_coverage','official_plurality_representative_correct','certainty_tie_author_verified')
    pairs = {arm:{mode:{key:paired_outcomes([q[key] for q in bank[arm]['modes'][mode]['per_question']],
                                            [q[key] for q in base[mode]['per_question']],ids)
                             for key in keys} for mode,_,_ in MODES} for arm in arms}
    return bank,pairs


def panel(run, task, arms, gpu, dev_path):
    dev = load_panel(dev_path,DEV_SHAS[task],task,'dev')
    fits = {}
    for arm in arms:
        summary,merge = bound_checkpoint(run,arm)
        fits[arm] = {'fit':summary,'merge':merge}
    directory = run/'eval'/f'gpu{gpu}'
    if task=='countdown':
        bank,pairs = countdown_panel(run,directory,arms,fits,gpu,dev)
    else:
        bank,pairs = math_panel(run,directory,arms,fits,gpu)
    return {'status':'COMPLETE','task':task,'gpu':gpu,'gpu_uuid':UUIDS[gpu], 'fits':fits,
            'arms':bank,'paired_vs_base':pairs,'test_used':False,'dev_sha256':DEV_SHAS[task]}


def pair_status(run, task):
    mapping = PAIR_GPUS[task]
    paths = {a:run/'pairs'/f'gpu{mapping[a]}'/a for a in ARMS}
    states = {a:read_json(p/'status.json') for a,p in paths.items()}
    if any(s['status'] not in TERMINAL for s in states.values()):
        raise ValueError('Canonical panel must wait for the per-device pair terminal receipts')
    return paths,states


def render_panel(report):
    lines = [f"# Turn42 {report['task']} Dev64 GPU{report['gpu']}", '',
             '| Arm | Cell | Accuracy | Generated tokens | Service GPU-s | Preemptions |',
             '|---|---|---:|---:|---:|---:|']
    for arm,data in report['arms'].items():
        for cell,row in data.get('metrics',data.get('modes')).items():
            accuracy = row.get('accuracy_pct',row.get('official_verify_first_pct'))
            elapsed = row.get('wall_s',row.get('service_wall_s'))
            lines.append(f"| {arm} | {cell} | {accuracy:.2f}% | {row['generated_tokens']:,} | "
                         f"{elapsed:.2f} | {row['preemptions']} |")
    if report['task']=='countdown':
        lines.extend(['','| Arm | K10 certainty tie accuracy | Same-pass sentinel parity | Plain/observed GPU-s |',
                      '|---|---:|---:|---:|'])
        for arm,data in report['arms'].items():
            s = data['contract']['certainty_sentinel']
            accuracy = data['modes']['sample_k10']['certainty_tie_official_pct']
            lines.append(f"| {arm} | {accuracy:.2f}% | {s['same_token_ids']}/{s['tickets']} | "
                         f"{s['plain_service_s']:.2f}/{s['observed_service_s']:.2f} |")
    return '\n'.join(lines)+'\n'


def write(out, report):
    atomic_json(out/'audited_summary.json',report)
    if 'arms' in report:
        p=out/'RESULT.md.tmp'
        p.write_text(render_panel(report))
        p.replace(out/'RESULT.md')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('pair','canonical','math-rollup'))
    p.add_argument('--task',choices=PAIR_GPUS,required=True)
    p.add_argument('--arm',choices=ARMS)
    p.add_argument('--gpu',type=int,choices=UUIDS)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--dev',type=Path)
    args=p.parse_args()
    if args.mode=='pair':
        if args.gpu!=PAIR_GPUS[args.task].get(args.arm) or not args.dev:
            p.error('Pair must match its physical training-card arrangement and isolated dev input')
        out=args.run/'pairs'/f'gpu{args.gpu}'/args.arm
        write(out,panel(args.run,args.task,(args.arm,),args.gpu,args.dev))
        return
    paths,statuses=pair_status(args.run,args.task)
    if args.mode=='canonical':
        if args.task!='countdown' or args.gpu!=1 or not args.dev:
            p.error('Canonical Countdown is evaluated on GPU1 using the isolated dev64')
        observed=tuple(a for a in ARMS if statuses[a]['status']=='COMPLETE')
        report=panel(args.run,args.task,observed,1,args.dev)
        report['pair_statuses']=statuses
        if len(observed)!=len(ARMS):
            report['status']='COMPLETE_WITH_MISSING_ARMS'
        write(args.run/'canonical_gpu1',report)
        return
    if args.task!='math':
        p.error('Math rollup is for the three independent same-card pair blocks')
    blocks={}
    for arm,path in paths.items():
        if statuses[arm]['status']!='COMPLETE':
            continue
        f=path/'audited_summary.json'
        block=read_json(f)
        if block['status']!='COMPLETE' or block['gpu']!=PAIR_GPUS['math'][arm] or set(block['arms'])!={'base',arm}:
            raise ValueError('MATH aggregate would mix hardware or include an undeclared comparison')
        blocks[arm]=block | {'pair_summary_sha256':digest(f)}
    write(args.run/'paired_panel',{'status':'COMPLETE' if len(blocks)==len(ARMS) else 'COMPLETE_WITH_MISSING_ARMS',
          'test_used':False,'scope':'Each comparison uses its own unchanged same-card Base',
          'task':'math','pair_statuses':statuses,'paired_blocks':blocks})


if __name__=='__main__':
    main()
