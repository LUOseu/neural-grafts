#!/usr/bin/env python3
"""Separate CPU audit of the Exploratory Turn37 Exit-DPO depth extension."""

import argparse
from math import isfinite
from pathlib import Path
import re

from formal_discovery import digest,read_json
from math_pilot_audit import bootstrap
from turn37_exit_eval_audit import (
    DECODE_SEED, DEV_SHA, EXIT_TRAIN, GPU_UUID, HERE, PEFT_TRAIN, RUNS, compare_modes, draw_identity,
    isolated_questions, read_arm, read_bank, stable_record, training_identity,
)


DEPTH_RUN=RUNS/'turn37_exit_native_depth/eval'
MAIN_RUN=RUNS/'turn37_exit_native_deveval/eval'
MAIN_REPORT=HERE/'gpu_runs/method_sprint/turn37_exit_audit'
OUT=HERE/'gpu_runs/method_sprint/turn37_exit_depth_audit'
MAIN_SHA={'summary.json':'d21724a83bc644458c696bb79900e5a10e17b716d5d8a538113d8edb57cc991c',
          'summary.md':'942579f67fb4eed83af584395175bdf43dacf7ba121d998f3c1828d59f88d121'}
DEPTHS=('sample_k8','sample_k12')
PIN_PATHS={'selected_k4':'/home/bks/thrift_method_sprint/results/turn37_exit_native_deveval/eval/arms/dpo/sample_k4.json',
           'dpo_checkpoint':'/home/bks/thrift_method_sprint/results/turn37_exit_fit/checkpoints/dpo.pt'}


def parse_prior_selection(path):
    pinned={}
    names={value:key for key,value in PIN_PATHS.items()}
    for line in path.read_text().splitlines():
        match=re.fullmatch(r'([0-9a-f]{64}) [ *](.+)',line)
        if not match or match[2] not in names:
            raise ValueError('Prior depth-selection inventory must identify the two original frozen archives')
        key=names[match[2]]
        if key in pinned:
            raise ValueError('Prior depth-selection inventory contains a duplicate input')
        pinned[key]=match[1]
    if set(pinned)!=set(PIN_PATHS):
        raise ValueError('Prior depth-selection inventory omits a required input')
    return pinned


def validate_depth_contract(contract,summary,original_dpo):
    if (contract.get('post_dev_selection_probe') is not True or contract.get('locked_loaded') is not False
            or contract.get('arm')!='dpo' or summary.get('arm')!='dpo' or summary.get('status')!='COMPLETE'
            or contract.get('dev_sha256')!=DEV_SHA or contract.get('seed')!=DECODE_SEED
            or tuple(contract.get('k_modes',()))!=DEPTHS or set(summary.get('receipt_sha256',{}))!=set(DEPTHS)
            or contract.get('grade_excluded_from_service_wall') is not True):
        raise ValueError('Expected explicitly after-dev Exit-DPO K8/K12 only, with the original dev64 and seed')
    old=original_dpo['contract']
    if (contract.get('checkpoint_sha256')!=old.get('checkpoint_sha256') or contract.get('exact_zero_head') is not False
            or contract.get('training_summary_sha256')!=old.get('training_summary_sha256')):
        raise ValueError('Depth extension cannot change the selected active DPO checkpoint or training receipt')
    device=summary['device']
    if (device!=original_dpo['device'] or device['gpu_uuid']!=GPU_UUID or device['max_tokens']!=2048
            or device['temperature']!=.6 or device['top_p']!=.95 or device['vllm_engine']!='V0'
            or device['vllm']!='0.8.5.post1' or contract['decoding']!=old['decoding']):
        raise ValueError('Depth extension changed model, evaluator, physical card or nucleus policy')


def read_depth(run,ids,original_dpo):
    root=run/'arms'/'dpo'
    contract_path, summary_path=root/'contract.json',root/'summary.json'
    contract,summary=read_json(contract_path),read_json(summary_path)
    if digest(contract_path)!=summary['contract_sha256']:
        raise ValueError('Depth contract could not be authenticated by its completed summary')
    validate_depth_contract(contract,summary,original_dpo)
    smoke_path=run/'preflight'/'dpo_gpu1.json'
    smoke=read_json(smoke_path)
    if (smoke.get('status')!='PASS' or smoke.get('no_test_access') is not True or smoke['model']!=summary['device']
            or smoke['logit_rows_checks']<=0 or {m['greedy'] for m in smoke['modes']}!={True,False}
            or any(m['identical_sequences']!=8 for m in smoke['modes'])):
        raise ValueError('Depth native zero-head parity did not pass on the dedicated GPU1 runtime')
    measured={}
    for mode in DEPTHS:
        data=read_bank(root/f'{mode}.json',{'receipt_sha256':summary['receipt_sha256'][mode]},'dpo',mode,ids,2048)
        record=data['record']
        if record.get('replay') is not False or record.get('mode')!=mode or record.get('arm')!='dpo':
            raise ValueError('Every depth row must come from an independent sampled native generation')
        for row in record['rows']:
            if (type(row['slot']) is not int or row['seed']!=DECODE_SEED+4096*row['slot']+row['q']
                    or row['finish_reason'] not in ('length','stop')
                    or row.get('strict_format',bool(row['strict_answer']))!=bool(row['strict_answer'])):
                raise ValueError('Depth draw seed, stop marker or strict-format label changed')
        clocks=[record['service_wall_s'],record['generation_wall_s'],record['grading_wall_s']]
        if any(t is None or t<0 or not isfinite(t) for t in clocks) or not clocks[0]>=clocks[1]>0:
            raise ValueError('Depth generation and service clocks must be independently measured')
        data['logistics']|={'mode_scope':'independent native V0 GPU1 generation',
                            'generation_wall_s':record['generation_wall_s'],'offline_grading_wall_s':record['grading_wall_s']}
        has_boxed=[r.get('has_boxed') for r in record['rows']]
        if has_boxed and all(type(x) is bool for x in has_boxed):
            data['totals']['boxed_syntactic_nonempty_ballot_pct']=100*sum(has_boxed)/len(has_boxed)
        measured[mode]=data
    return {'contract':contract,'contract_sha256':digest(contract_path),'summary_sha256':digest(summary_path),
            'smoke_sha256':digest(smoke_path),'setup_s':summary['setup_s'],'warmup_s':summary.get('warmup_s'),
            'device':summary['device'],'modes':measured}


def paired_depth(left,right,ids):
    x,y=left['questions'],right['questions']
    result=compare_modes(x,y,ids)
    for key in ('length_cutoff_tickets','strict_format_tickets','normalized_format_tickets'):
        ratios=[100*(a[key]/a['ticket_count']-b[key]/b['ticket_count']) for a,b in zip(x,y)]
        result[f'{key}_paired_difference_pp']={'mean':sum(ratios)/len(ratios),'question_bootstrap_95':bootstrap(ratios),
                                            'by_question':dict(zip(ids,ratios))}
    l,r=left['raw'],right['raw']
    shared=min(len(l[0]),len(r[0]))
    result['aligned_nominal_seed_draw_identity']=draw_identity([a[:shared] for a in l],[b[:shared] for b in r],ids)
    return result


def analyze(run,main_run,main_report,dev,training,peft_train,pin_file):
    if any(digest(main_report/name)!=checksum for name,checksum in MAIN_SHA.items()):
        raise ValueError('The original fourteen-mode Dev64 result must remain unchanged')
    ids=[q['source_row_id'] for q in isolated_questions(dev,'dev',DEV_SHA,64)]
    approved=read_json(main_report/'summary.json')
    if approved.get('status')!='COMPLETE' or approved['question_ids']!=ids:
        raise ValueError('Original completed Dev64 question identities differ from depth extension')
    main={name:read_arm(main_run,name,ids) for name in ('base','dpo')}
    pinned=parse_prior_selection(pin_file)
    dpo4=main['dpo']['modes']['sample_k4']
    origin=training_identity('dpo',main['dpo'],training,peft_train)
    depth=read_depth(run,ids,main['dpo'])
    adopted=training_identity('dpo',depth,training,peft_train)
    if (digest(main_run/'arms/dpo/sample_k4.json')!=pinned['selected_k4']
            or digest(training/'checkpoints/dpo.pt')!=pinned['dpo_checkpoint']
            or depth['contract']['checkpoint_sha256']!=pinned['dpo_checkpoint'] or adopted!=origin):
        raise ValueError('Post-dev selection did not preserve the selected K4 receipt and checkpoint SHA')
    banks={'dpo/sample_k4':dpo4}|{f'dpo/{mode}':v for mode,v in depth['modes'].items()}|{
        f'base/{mode}':main['base']['modes'][mode] for mode in ('sample_k4',*DEPTHS)}
    tasks=[(f'dpo/{mode}',f'base/{mode}') for mode in ('sample_k4',*DEPTHS)]+[
          ('dpo/sample_k8','dpo/sample_k4'), ('dpo/sample_k12','dpo/sample_k4'), ('dpo/sample_k12','dpo/sample_k8')]
    compare={f'{left}_vs_{right}':paired_depth(banks[left],banks[right],ids) for left,right in tasks}
    measured={key:{k:v for k,v in bank.items() if k not in ('raw','record')} for key,bank in banks.items()}
    return {'status':'COMPLETE','scope':'Exploratory follow-up on the same Dev64 that selected Exit-DPO',
            'post_dev_selection_probe':True,'question_ids':ids,'device':depth['device'],
            'setup_s':depth['setup_s'],'warmup_s':depth['warmup_s'],
            'provenance':{'analysis_sha256':digest(__file__),'frozen_dev_sha256':DEV_SHA,
                'untouched_main_report_sha256':MAIN_SHA,'prior_selection_inventory_sha256':digest(pin_file),
                'prior_selection_hashes':pinned, 'depth_contract_sha256':depth['contract_sha256'],
                'depth_summary_sha256':depth['summary_sha256'],'zero_smoke_sha256':depth['smoke_sha256'],
                'current_runner_sha256':depth['contract']['runner_sha256'],
                'original_runner_sha256':main['dpo']['contract']['runner_sha256']},
            'checkpoint_training_identity':adopted,'modes':measured,'paired':compare}


def markdown(result):
    lines=['# Turn37 · Exit-DPO depth supplement','',
           'Exit-DPO was selected using this development panel before the new K8/K12 generations. '
           'These comparisons are exploratory. The original 14-mode evaluation remains separate.', '',
           '| Sampling arm | Normalized score / coverage | Strict score / coverage | Strict / normalized format | Length cutoff | Generated tokens | Service seconds | Service GPU-h |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for arm in ('base','dpo'):
        for mode in ('sample_k4','sample_k8','sample_k12'):
            entry=result['modes'][f'{arm}/{mode}']; s,t=entry['totals'],entry['logistics']
            lines.append(f"| `{arm}/{mode}` | {s['normalized_accuracy_pct']:.2f}% / {s['normalized_coverage_pct']:.2f}% | "
                         f"{s['strict_accuracy_pct']:.2f}% / {s['strict_coverage_pct']:.2f}% | "
                         f"{s['strict_nonempty_ballot_pct']:.2f}% / {s['normalized_nonempty_ballot_pct']:.2f}% | "
                         f"{s['length_cutoff_ballot_pct']:.2f}% | {s['generation_tokens']:,} | "
                         f"{t['service_wall_s']:.2f} | {t['native_batch_gpu_h']:.5f} |")
    lines+=['','## Paired comparisons across the 64 questions','',
            '| Contrast | Normalized accuracy ∆ pp [95% CI] | Gains / losses | Normalized coverage ∆ pp [95% CI] | Strict accuracy ∆ pp [95% CI] |',
            '|---|---:|---:|---:|---:|']
    def fmt(x):
        lo,hi=x['paired_bootstrap_95_pp']; return f"{x['accuracy_delta_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}]"
    for name,pair in result['paired'].items():
        a=pair['normalized_accuracy']
        lines.append(f"| `{name}` | {fmt(a)} | {a['rescued']} / {a['lost']} | {fmt(pair['normalized_coverage'])} | {fmt(pair['strict_accuracy'])} |")
    lines+=['','K4, K8 and K12 are independent native batches using one frozen seed schedule. The JSON records exact '
            'matched-slot token and answer identities, paired formatting/cap changes and every question outcome. '
            'Kernel and scheduler behavior can differ across batch depths. Timing includes generation and decode, '
            'with setup, warmup and grading excluded.']
    return '\n'.join(lines)+'\n'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=DEPTH_RUN)
    p.add_argument('--main-run',type=Path,default=MAIN_RUN)
    p.add_argument('--main-report',type=Path,default=MAIN_REPORT)
    p.add_argument('--dev',type=Path,default=HERE/'math_l5_dev64.json')
    p.add_argument('--training',type=Path,default=EXIT_TRAIN)
    p.add_argument('--peft-train',type=Path,default=PEFT_TRAIN)
    p.add_argument('--pin-file',type=Path)
    p.add_argument('--out',type=Path,default=OUT)
    args=p.parse_args()
    if args.out.resolve() in (args.main_report.resolve(),args.run.resolve()) or any(
            'locked_turn29' in p.resolve().parts for p in (args.run,args.dev,args.main_run,args.out,args.main_report)):
        raise ValueError('The independent depth audit requires an isolated non-locked output path')
    pin=args.pin_file or args.run.parent/'prior_selection_sha256s.txt'
    ledger=analyze(args.run,args.main_run,args.main_report,args.dev,args.training,args.peft_train,pin)
    stable_record(args.out/'summary.json',ledger)
    stable_record(args.out/'summary.md',markdown(ledger),markdown=True)


if __name__=='__main__':
    main()
