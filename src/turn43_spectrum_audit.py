#!/usr/bin/env python3
"""Compare two immutable no-update first-batch spectra in their shared PEFT coordinates."""

import argparse
import math
from pathlib import Path

from formal_discovery import atomic_json, digest, read_json
from turn40_data import load_panel
from turn40_grpo_train import optimizer_plan
from turn42_training_audit import TASKS


def read_spectrum(folder,task,source):
    config=TASKS[task]
    support=load_panel(source,config['sha'],task)
    sp=folder/'gradient_spectrum.json'
    cp=folder/'contract.json'
    rp=folder/'summary.json'
    spectrum,contract,summary=map(read_json,(sp,cp,rp))
    wanted=optimizer_plan(120,1,config['per_step'],40126)[0]
    if (summary['status']!='COMPLETE' or summary['optimizer_updates']!=0
            or summary['diagnostic']!='first_batch_gradient_spectrum' or summary['task']!=task
            or summary['gradient_spectrum_sha256']!=digest(sp) or summary['contract_sha256']!=digest(cp)
            or not contract['gradient_spectrum_only'] or contract['steps']!=1 or contract['seed']!=40126
            or contract['layers']!=list(range(28)) or contract['support_manifest_sha256']!=config['sha']
            or spectrum['questions']!=[support[i]['source_row_id'] for i in wanted]
            or spectrum['optimizer_updates']!=0 or spectrum['initial_adapter_sha256']!=spectrum['final_adapter_sha256']
            or [row['layer'] for row in spectrum['layers']]!=list(range(28))
            or len(spectrum['rewards'])!=8*len(wanted) or summary['rollouts']!=len(spectrum['rewards'])
            or spectrum['old_live_values_checked']!=spectrum['completion_tokens']
            or not math.isclose(sum(row['squared_norm'] for row in spectrum['layers']),spectrum['total_squared_norm'])):
        raise ValueError(f'Spectrum changed the frozen first-batch, initialization, or no-update contract: {task}')
    slim={k:v for k,v in spectrum.items() if k != 'samples'}
    return slim | {'spectrum_sha256':digest(sp),'summary_sha256':digest(rp),'contract_sha256':digest(cp)}


def build(root,inputs):
    tasks={task:read_spectrum(root/task/'gradient_spectrum',task,inputs/config['manifest'])
           for task,config in TASKS.items()}
    same_init=tasks['countdown']['initial_adapter_sha256']==tasks['math']['initial_adapter_sha256']
    if not same_init:
        raise ValueError('The two diagnostic spectra require identical Full‑28 adapter initialization bytes')
    return {'status':'COMPLETE','same_initial_adapter_bytes':same_init,'locked_split_used':False,
            'scope':'One scheduled support rollout batch per task. Energy is the squared Frobenius norm '
                    'of the grouped policy-objective gradient in the initial LoRA factor coordinates.',
            'tasks':tasks}


def render(report):
    tasks=report['tasks']
    pct=lambda value:f'{value:.2%}' if value is not None else '—'
    text=['# Turn 43 first-batch gradient spectra','',report['scope'],'',
          '| Suffix depth | Countdown energy | MATH L5 energy |','|---:|---:|---:|']
    for n in (2,4,8,14,28):
        text.append(f"| {n} | "+' | '.join(pct(tasks[k]['tail_energy_fraction'][str(n)]) for k in TASKS)+' |')
    text+=['','| Layer | Countdown Frobenius norm | Countdown energy | MATH Frobenius norm | MATH energy |',
           '|---:|---:|---:|---:|---:|']
    for i in range(28):
        rows=[tasks[k]['layers'][i] for k in TASKS]
        cells=' | '.join(f"{r['frobenius_norm']:.7f} | {pct(r['energy_fraction'])}" for r in rows)
        text.append(f'| {i} | {cells} |')
    return '\n'.join(text)+'\n'


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--inputs',type=Path,required=True)
    args=parser.parse_args()
    result=build(args.root,args.inputs)
    atomic_json(args.root/'gradient_spectrum_audit.json',result)
    (args.root/'GRADIENT_SPECTRUM.md').write_text(render(result))
