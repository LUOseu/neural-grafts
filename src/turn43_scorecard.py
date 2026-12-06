#!/usr/bin/env python3
"""Render one auditable Dev64 scorecard for the Turn 43 depth study."""

import argparse
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

from formal_discovery import digest, read_json
from turn43_math_eval import SEEDS


ORDER=('last8','last14')
GPU={'last8':0,'last14':1}
TITLE={'base':'Base','last2':'Last2','last4':'Last4','last8':'Last8','last14':'Last14','full':'Full‑28',
       'last4_step015':'Last4 step 15','last4_step030':'Last4 step 30',
       'full_step015':'Full‑28 step 15','full_step030':'Full‑28 step 30'}


def checked_group(arm,k,seeds):
    scores=[arm['metrics'][f'seed_{seed}/sample_k{k}'] for seed in seeds]
    if any(x['preemptions']!=0 for x in scores):
        raise ValueError('Scored arm has scheduler preemptions')
    return f"{mean(x['accuracy_pct'] for x in scores):.2f}% · {mean(x['wall_s'] for x in scores):.2f}s"


def build(root,previous):
    checkpoint=root/'checkpoint_probe/audited_summary.json'
    new_c=root/'countdown/pairs/gpu3/last8/audited_summary.json'
    old_c=previous/'countdown/canonical_gpu1/audited_summary.json'
    cbase=root/'countdown/base_cross_card_token_parity.json'
    gradients=root/'gradient_spectrum_audit.json'
    training=root/'training_audit.json'
    r,c,old,parity,g,t=map(read_json,(checkpoint,new_c,old_c,cbase,gradients,training))
    sources=[checkpoint,new_c,old_c,cbase,gradients,training]
    if (r['status']!=c['status'] or r['status']!='COMPLETE' or r['test_used'] or c['test_used']
            or old['test_used'] or tuple(r['seeds'])!=SEEDS or c['gpu']!=3 or old['gpu']!=1
            or g['locked_split_used'] or t['locked_split_used']
            or any(x['identical_token_trajectories']!=x['trials'] for x in parity['modes'].values())):
        raise ValueError('The sealed Turn43, frozen Dev64 and exact cross-card Base inputs are required')
    text=['# Turn 43 depth study','',
          'All new scores use frozen Dev64. Native timing stays within physical-card comparison blocks. '
          'The three MATH decode seeds resample the same 64 development questions.', '',
          '## First-batch LoRA factor gradient energy','',
          '| Last layers | Countdown | MATH L5 |','|---:|---:|---:|']
    for n in (2,4,8,14):
        text.append(f"| {n} | "+' | '.join(f"{g['tasks'][k]['tail_energy_fraction'][str(n)]:.2%}"
                                        for k in ('countdown','math'))+' |')
    text+=['','## Countdown depth curve','',
           'The Base trajectories are identical across the two Countdown panels. GPU-s shown here are the measurements from each arm’s own card.','',
           '| Depth | GPU | Greedy K1 | K4 verified coverage | K10 verified coverage | K10 plurality | K10 GPU-s |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for arm in ('base','last2','last4','last8','full'):
        group=c if arm=='last8' else old
        cells=group['arms'][arm]['modes']
        if set(cells)!={'greedy_k1','sample_k4','sample_k10'} or any(x['preemptions']!=0 for x in cells.values()):
            raise ValueError('Incomplete or preempted Countdown panel')
        cov=' | '.join(f"{cells[k]['official_verify_first_pct']:.2f}%" for k in ('greedy_k1','sample_k4','sample_k10'))
        ten=cells['sample_k10']
        text.append(f"| {TITLE[arm]} | {group['gpu']} | {cov} | {ten['official_plurality_pct']:.2f}% | {ten['service_wall_s']:.2f} |")
    here_base=c['arms']['base']['modes']['sample_k10']
    text.extend(['',f"GPU3’s same-card Base K10 cost was {here_base['service_wall_s']:.2f}s.",'',
                 '## MATH L5 new suffixes','',
                 'Cells report mean accuracy and measured mean GPU-s over the applicable decode seeds.', '',
                 '| GPU | Arm | Greedy K1 | K4 · 2 seeds | K8 · 3 seeds | K12 · 3 seeds |',
                 '|---:|---|---:|---:|---:|---:|'])
    for arm in ORDER:
        gpu=GPU[arm]
        fp=root/'math/pairs'/f'gpu{gpu}'/arm/'audited_summary.json'
        if not fp.exists():
            terminal=read_json(fp.with_name('status.json'))['status']
            if terminal not in ('FAILED_FIT','SKIPPED_INCOMPLETE_FIT','FAILED_EVAL'):
                raise ValueError(f'MATH {arm} still awaits evaluation')
            text.append(f'| {gpu} | {TITLE[arm]} | {terminal} | — | — | — |')
            continue
        pair=read_json(fp)
        sources.append(fp)
        if (pair['test_used'] or pair['status']!='COMPLETE' or pair['gpu']!=gpu
                or t['tasks']['math'][arm]['status']!='COMPLETE'):
            raise ValueError('A current, complete, same-device training/evaluation pair is required')
        for member in ('base',arm):
            rows=pair['arms'][member]
            greedy=rows['metrics'][f'seed_{SEEDS[0]}/greedy_k1']
            if len(rows['metrics'])!=9 or greedy['preemptions']!=0:
                raise ValueError('Incomplete new-depth native inference profile')
            one=f"{greedy['accuracy_pct']:.2f}% · {greedy['wall_s']:.2f}s"
            rest=' | '.join(checked_group(rows,k,SEEDS[:2] if k==4 else SEEDS) for k in (4,8,12))
            text.append(f'| {gpu} | {TITLE[member]} | {one} | {rest} |')
    text+=['','## Turn 42 checkpoint replay on GPU2','',
           '| Checkpoint | K8 · 3 seeds | K12 · 3 seeds |','|---|---:|---:|']
    for arm in ('base','last4_step015','last4_step030','full_step015','full_step030'):
        scores=r['arms'][arm]
        if len(scores['metrics'])!=6:
            raise ValueError('Checkpoint replay must contain all six paired decode cells')
        text.append(f'| {TITLE[arm]} | '+ ' | '.join(checked_group(scores,k,SEEDS) for k in (8,12))+' |')
    text+=['','## Turn 43 training cost and BF16 fidelity','',
           '| Task | Arm | GPU-h | Optimizer GPU-h | Peak KL | BF16 RMS error/update |',
           '|---|---|---:|---:|---:|---:|']
    for task,arms in t['tasks'].items():
        for arm,row in arms.items():
            merge=root/task/'fit'/arm/'merge_gate.json'
            ratio=read_json(merge).get('rounding_to_delta_rms') if merge.is_file() else None
            formatted=f'{ratio:.5f}' if ratio is not None else '—'
            if row['status'] not in ('COMPLETE','EARLY_STOP_KL_LIMIT'):
                text.append(f"| {task} | {TITLE[arm]} | {row['status']} | — | — | {formatted} |")
                continue
            text.append(f"| {task} | {TITLE[arm]} | {row['fit_gpu_h']:.3f} | "
                        f"{row['timing']['optimizer_s']/3600:.3f} | {row['peak_policy_kl_nats']:.5f} | {formatted} |")
    failed=root/'math/fit_attempts/last14_failed_attempt_cost.json'
    if failed.is_file():
        attempt=read_json(failed)
        text.extend(['',f"The earlier Last14 attempt stopped at step 4 with CUDA OOM. It used approximately "
                        f"{attempt['gpu_h']:.3f} additional GPU-h, measured from the worker log’s file timestamps. "
                        'The Last14 fit in the table uses cached-tail activation rematerialization.'])
        sources.append(failed)
    text+=['','## Verified inputs','']
    for path in sources:
        label=path.relative_to(root) if path.is_relative_to(root) else Path('turn42')/path.relative_to(previous)
        link=label if path.is_relative_to(root) else Path('..')/label
        text.append(f'- [{label}]({link}) · SHA-256 `{digest(path)}`')
    return '\n'.join(text)+'\n'


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--previous',type=Path,required=True)
    args=parser.parse_args()
    result=build(args.root,args.previous)
    out=args.root/'RESULT.md'
    with NamedTemporaryFile(mode='w',dir=out.parent,prefix='.turn43-scorecard-',delete=False) as stream:
        stream.write(result)
        candidate=Path(stream.name)
    candidate.replace(out)
