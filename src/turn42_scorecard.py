#!/usr/bin/env python3
"""Render the sealed Turn42 same-card results without pooling device-specific timings."""

import argparse
from pathlib import Path

from formal_discovery import digest, read_json


ARMS = ('last2','last4','full')
NAMES = {'base':'Base','last2':'Last2','last4':'Last4','full':'Full‑28'}
COUNTDOWN_MODES = ('greedy_k1','sample_k4','sample_k10')
MATH_MODES = ('seed_370633/greedy_k1','seed_370633/sample_k4','seed_390729/sample_k4',
              'seed_370633/sample_k8','seed_390729/sample_k8','seed_370633/sample_k12')


def valid_rows(receipt,expected,key):
    rows = receipt[key]
    if set(rows)!=set(expected) or any(row['preemptions']!=0 for row in rows.values()):
        raise ValueError('Incomplete or preempted native evaluation cannot enter the scorecard')
    return rows


def build(root):
    cd_path = root/'countdown/canonical_gpu1/audited_summary.json'
    ma_path = root/'math/paired_panel/audited_summary.json'
    tr_path = root/'training_audit.json'
    cd,ma,tr = (read_json(path) for path in (cd_path,ma_path,tr_path))
    if (cd['gpu']!=1 or cd['test_used'] or ma['test_used'] or tr['locked_split_used']
            or any(x['status'] not in ('COMPLETE','COMPLETE_WITH_MISSING_ARMS') for x in (cd,ma))):
        raise ValueError('Expected the sealed Dev64-only panels')
    for task,observed in (('countdown',cd['fits']),('math',ma['paired_blocks'])):
        if any(tr['tasks'][task]['arms'][a]['status']!='COMPLETE' for a in observed):
            raise ValueError('Wait for the terminal training audit of every evaluated arm')
    count = 0
    lines = ['# Turn 42 Dev64 scorecard', '',
             'Countdown uses one physical GPU. Each MATH score and time is paired with its own unchanged Base on the same physical GPU.',
             '', '## Countdown on GPU1', '',
             '| Arm | K1 coverage | K4 coverage | K10 coverage | K10 plurality | K10 certainty tie | K1 / K4 / K10 GPU-s |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for a in ('base',*ARMS):
        if a not in cd['arms']:
            state = cd['pair_statuses'][a]['status']
            lines.append(f'| {NAMES[a]} | {state} | — | — | — | — | — |')
            continue
        rows = valid_rows(cd['arms'][a],COUNTDOWN_MODES,'modes')
        count += len(rows)
        k1,k4,k10 = (rows[mode] for mode in COUNTDOWN_MODES)
        cov = ' | '.join(f"{row['official_verify_first_pct']:.2f}%" for row in (k1,k4,k10))
        times = ' / '.join(f"{row['service_wall_s']:.2f}" for row in (k1,k4,k10))
        lines.append(f"| {NAMES[a]} | {cov} | {k10['official_plurality_pct']:.2f}% | "
                     f"{k10['certainty_tie_official_pct']:.2f}% | {times} |")
    lines += ['', '## MATH Level 5', '',
              'Each cell shows accuracy and native generation GPU-s. The split contains 64 frozen development questions.', '',
              '| GPU | Arm | Greedy K1 | K4 seed 1 | K4 seed 2 | K8 seed 1 | K8 seed 2 | K12 seed 1 |',
              '|---:|---|---:|---:|---:|---:|---:|---:|']
    for a in ARMS:
        if a not in ma['paired_blocks']:
            state = ma['pair_statuses'][a]['status']
            lines.append(f'| — | {NAMES[a]} | {state} | — | — | — | — | — |')
            continue
        block = ma['paired_blocks'][a]
        for member in ('base',a):
            rows = valid_rows(block['arms'][member],MATH_MODES,'metrics')
            count += len(rows)
            cells = ' | '.join(f"{rows[k]['accuracy_pct']:.2f}% · {rows[k]['wall_s']:.2f}" for k in MATH_MODES)
            lines.append(f"| {block['gpu']} | {NAMES[member]} | {cells} |")
    lines += ['', '## Training and BF16 rounding', '',
              '| Task | Arm | Training GPU-h | Optimizer GPU-h | Peak KL | Caps | Support rewards, by epoch | BF16 error / ideal update RMS |',
              '|---|---|---:|---:|---:|---:|---|---:|']
    for task in ('countdown','math'):
        for a in ARMS:
            row = tr['tasks'][task]['arms'][a]
            if row['status']=='PENDING':
                state = row['queue']['status'] if row['queue'] else 'PENDING'
                lines.append(f'| {task} | {NAMES[a]} | {state} | — | — | — | — | — |')
                continue
            gate = root/task/'fit'/a/'merge_gate.json'
            ratio = read_json(gate).get('rounding_to_delta_rms') if gate.is_file() else None
            weighted = f'{ratio:.5f}' if ratio is not None else '—'
            epochs = ' / '.join(f"{e['reward_rate']:.2%}" for e in row['epochs']) or '—'
            kl = row['peak_policy_kl_nats']
            peak = f'{kl:.4f}' if kl is not None else '—'
            lines.append(f"| {task} | {NAMES[a]} | {row['fit_gpu_h']:.3f} | {row['timing']['optimizer_s']/3600:.3f} | "
                         f"{peak} | {row['truncation_rate']:.2%} | {epochs} | {weighted} |")
    lines += ['', f'All {count} scored cells recorded zero scheduler preemptions. The 256-question locked panels were excluded.',
              '', '## Audited inputs', '']
    for p in (cd_path,ma_path,tr_path):
        relative = p.relative_to(root)
        lines.append(f'- [{relative}]({relative}) · SHA-256 `{digest(p)}`')
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args()
    result=build(args.root)
    out=args.root/'RESULT.md'
    temporary=out.with_suffix('.md.tmp')
    temporary.write_text(result)
    temporary.replace(out)
