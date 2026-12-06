#!/usr/bin/env python3
"""Audit the zero-preemption MATH depth matrix with a same-card anchor per mode."""

import argparse
from pathlib import Path

from blackbox_factorial import paired
from formal_discovery import atomic_json,digest,read_json
from turn38_zero_preempt_audit import read_clean,score

MODES=('greedy_k1','sample_k1','sample_k4','sample_k8','sample_k12')


def build(paths):
    modes={}
    specs=set()
    for p in paths:
        summary,receipts=read_clean(p)
        contract=read_json(p/'contract.json')
        if not summary['device']['enable_lora'] or not contract['arm_specs_sha256']:
            raise ValueError('Missing matched B registry/runtime')
        specs.add(contract['arm_specs_sha256'])
        for path,r in receipts.items():
            arm,mode=path.split('/')
            if mode not in modes:
                modes[mode]={'device':summary['device'],'arms':{}}
            entry=modes[mode]
            if entry['device']!=summary['device'] or arm in entry['arms']:
                raise ValueError('Depth comparison must share same physical GPU and runtime without duplicates')
            entry['arms'][arm]=score(r)|{'checkpoint':r['checkpoint'],'receipt_sha256':summary['receipts_sha256'][path]}
    if set(modes)!=set(MODES):
        raise ValueError('Missing requested modes')
    canonical=set(modes[MODES[0]]['arms'])
    for mode,v in modes.items():
        if 'base' not in v['arms'] or set(v['arms'])!=canonical:
            raise ValueError('Mode lacks a complete and matched anchor/arm roster')
        v['paired_vs_base']={arm:paired(s['correctness'],v['arms']['base']['correctness'])
                             for arm,s in v['arms'].items() if arm!='base'}
    return {'status':'COMPLETE','arm_specs_sha256':sorted(specs),'modes':modes,
            'supports_cross_mode_latency_claim':len({x['device']['gpu_uuid'] for x in modes.values()})==1}


def markdown(d):
    lines=['# Turn38-B · MATH L5 zero-preemption study','',
           'Each row compares all policies on one physically matched RTX 3090 at the same K and decoder settings. '
           'Timing is warm native V0 evaluation, including first use of a changed adapter. '
           'The training objective and fit audit are recorded in the source fit receipts.','']
    for m in MODES:
        v=d['modes'][m]
        lines += [f'## {m} · {v["device"]["gpu_uuid"]}', '',
                  '| Arm | Accuracy | Coverage | Strict score | Strict format | Cap | Repetition | Seconds | ∆ pp vs Base [95% CI] |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for name,r in v['arms'].items():
            diff=v['paired_vs_base'].get(name)
            text='—'
            if diff:
                a,b=diff['paired_bootstrap_95_pp']
                text=f"{diff['accuracy_delta_pp']:+.2f} [{a:+.2f}, {b:+.2f}]"
            n=r['sample_count']
            lines.append(f"| {name} | {r['accuracy_pct']:.2f}% | {r['coverage_pct']:.2f}% | {r['strict_pct']:.2f}% | "
                         f"{100*r['strict_format_count']/n:.2f}% | {100*r['truncated_count']/n:.2f}% | {r['repetitions']} | "
                         f"{r['wall_s']:.2f} | {text} |")
        lines.append('')
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('lanes',nargs='+',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    result=build(a.lanes)
    atomic_json(a.out/'audit.json',result)
    (a.out/'audit.md').write_text(markdown(result))
