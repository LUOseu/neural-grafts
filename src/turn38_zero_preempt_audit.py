#!/usr/bin/env python3
"""Audit the clean scheduler rerun against the immutable Turn37 observations."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from blackbox_factorial import paired
from formal_discovery import atomic_json, digest, read_json
from turn38_zero_preempt_eval import repeats
from turn37_data import DEV_SHA

HERE=Path(__file__).resolve().parent
LOCAL=HERE/'gpu_runs/method_sprint/bks'


def same_slots(before,after):
    key=lambda r:(r['q'],r['slot'],r['seed'])
    left={key(r):r for r in before}
    right={key(r):r for r in after}
    if len(left)!=len(before) or len(right)!=len(after):
        raise ValueError('Repeated request coordinate')
    overlap=sorted(set(left)&set(right))
    if not overlap:
        raise ValueError('No aligned question/slot seeds')
    buckets=defaultdict(list)
    for k in overlap:
        buckets[k[0]].append(int(right[k]['correct'])-int(left[k]['correct']))
    values=np.asarray([np.mean(r) for r in buckets.values()])*100
    rng=np.random.default_rng(380010)
    bootstrap=values[rng.integers(0,len(values),size=(6000,len(values)))].mean(axis=1)
    return {'common_slots':len(overlap), 'independent_question_count':len(values),
            'paired_token_mismatches':sum(left[k]['token_ids']!=right[k]['token_ids'] for k in overlap),
            'paired_answer_mismatches':sum(left[k]['answer']!=right[k]['answer'] for k in overlap),
            'before_correct_slots':sum(left[k]['correct'] for k in overlap),
            'after_correct_slots':sum(right[k]['correct'] for k in overlap),
            'before_repeat_slots':sum(repeats(left[k]['token_ids']) for k in overlap),
            'after_repeat_slots':sum(repeats(right[k]['token_ids']) for k in overlap),
            'paired_correctness_pp':float(values.mean()),
            'paired_question_bootstrap_95_pp':np.quantile(bootstrap,[.025,.975]).tolist()}


def score(receipt):
    by_q=defaultdict(list)
    rows=receipt['rows']
    for r in rows: by_q[r['q']].append(r)
    if sorted(by_q)!=list(range(64)):
        raise ValueError('Wrong dev64 frame')
    slots=len(rows)//64
    correct={}; strict={}; cov={}
    for q,group in by_q.items():
        if [r['slot'] for r in group]!=list(range(slots)):
            raise ValueError('Incomplete question slot bank')
        for label,key,flag in ((correct,'answer','correct'),(strict,'strict_answer','strict_correct')):
            counts=Counter(r[key] for r in group if r[key])
            winner=counts.most_common(1)[0][0] if counts else ''
            label[q]=any(r[key]==winner and r[flag] for r in group)
        cov[q]=any(r['correct'] for r in group)
    return {'accuracy_pct':100*sum(correct.values())/64,'strict_pct':100*sum(strict.values())/64,
            'coverage_pct':100*sum(cov.values())/64,'generated_tokens':sum(r['tokens'] for r in rows),
            'truncated_count':sum(r['finish_reason']=='length' for r in rows),
            'strict_format_count':sum(bool(r['strict_answer']) for r in rows),
            'repetitions':sum(r['periodic_repetition'] if 'periodic_repetition' in r else repeats(r['token_ids'])
                              for r in rows),'sample_count':len(rows),'wall_s':receipt['service_wall_s'],
            'correctness':[correct[q] for q in range(64)],'preemptions':receipt.get('preemptions')}


def read_clean(path):
    d=read_json(path/'summary.json')
    contract=read_json(path/'contract.json')
    if (d['status']!='COMPLETE' or contract['dev_sha256']!=DEV_SHA or contract['locked_loaded']
            or digest(path/'contract.json')!=d['contract_sha256'] or d['device']!=contract['device']):
        raise ValueError('A complete frozen dev-only eval is required')
    receipts={}
    for name,checksum in d['receipts_sha256'].items():
        f=path/'arms'/f'{name}.json'
        if digest(f)!=checksum:
            raise ValueError(f'Invalid receipt SHA for {name}')
        r=read_json(f)
        if r['preemptions']!=0:
            raise ValueError('Nonzero-preemption output is not a clean result')
        receipts[name]=r
    return d,receipts


def compare_diagnostic(path):
    summary,clean=read_clean(path)
    archives={}
    for arm in ('base','dpo'):
        for k in (4,8,12):
            p=LOCAL/'turn37_exit_native_deveval'/'eval'/'arms'/arm
            if arm=='dpo' and k!=4:
                p=LOCAL/'turn37_exit_native_depth'/'eval'/'arms'/'dpo'
            f=p/f'sample_k{k}.json'
            saved=read_json(p/'summary.json')
            if digest(f)!=saved['receipt_sha256'][f'sample_k{k}']:
                raise ValueError('Turn37 archive reference hash changed')
            archives[f'{arm}/sample_k{k}']=read_json(f)
    differences={name:same_slots(archives[name]['rows'],r['rows']) for name,r in clean.items()}
    per_depth={}
    for arm in ('base','dpo'):
        for k in (8,12):
            low=f'{arm}/sample_k4'; high=f'{arm}/sample_k{k}'
            per_depth[f'{arm}/sample_k{k}']={'turn37':same_slots(archives[low]['rows'],archives[high]['rows']),
                                            'turn38_zero_preempt':same_slots(clean[low]['rows'],clean[high]['rows'])}
    metrics={key:score(r) for key,r in clean.items()}
    relevant_paired={f'dpo_vs_base/k{k}':paired(metrics[f'dpo/sample_k{k}']['correctness'],
                                             metrics[f'base/sample_k{k}']['correctness']) for k in (4,8,12)}
    relevant_paired['dpo_k4_vs_base_k12']=paired(metrics['dpo/sample_k4']['correctness'],metrics['base/sample_k12']['correctness'])
    return {'status':'COMPLETE','device':summary['device'],'raw_receipts_sha256':summary['receipts_sha256'],
            'archive':{name:score(r) for name,r in archives.items()},'clean':metrics,
            'clean_vs_archive_same_slots':differences,'cross_depth_common_k4_slots':per_depth,
            'paired_clean_quality':relevant_paired}


def render(report):
    lines=['# Turn38-A · MATH L5, no-recompute rerun','',
           '| Arm | Turn37 accuracy | Clean accuracy | Clean coverage | Repeat old→clean | Clean cap count | Clean seconds | Preemptions |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key,c in report['clean'].items():
        b=report['archive'][key]
        lines.append(f"| {key} | {b['accuracy_pct']:.2f}% | {c['accuracy_pct']:.2f}% | {c['coverage_pct']:.2f}% | "
                     f"{b['repetitions']}→{c['repetitions']} | {c['truncated_count']} | {c['wall_s']:.2f} | {c['preemptions']} |")
    lines+=['','| Arm | K4-overlap correct slots, old K4→K | K4-overlap correct slots, clean K4→K | Clean exact token mismatches |',
            '|---|---:|---:|---:|']
    for key,x in report['cross_depth_common_k4_slots'].items():
        a,b=x['turn37'],x['turn38_zero_preempt']
        lines.append(f"| {key} | {a['before_correct_slots']}→{a['after_correct_slots']} | "
                     f"{b['before_correct_slots']}→{b['after_correct_slots']} | {b['paired_token_mismatches']}/{b['common_slots']} |")
    lines+=['','Same question/slot seeds define paired coordinates; bootstrap resamples the questions. '
            'The rerun changes adapter-runtime configuration and the effective batch capacity as well as eliminating recompute. '
            'It measures the clean operating condition. Isolation of the individual scheduler mechanism requires a matched one-factor intervention.','']
    return '\n'.join(lines)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=LOCAL/'turn38_zero_diagnostic/eval')
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    value=compare_diagnostic(args.run)
    atomic_json(args.out/'audit.json',value)
    (args.out/'audit.md').write_text(render(value))
