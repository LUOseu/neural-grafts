#!/usr/bin/env python3
"""Seal paired MATH depth results and clustered seed replications."""

import argparse
from pathlib import Path
from statistics import median

import numpy as np

from blackbox_factorial import paired
from formal_discovery import atomic_json,digest,read_json
from turn37_data import DEV_SHA
from turn38_zero_preempt_audit import score
from turn39_merged_eval import ARMS,CORE,PRIMARY,SECOND,cells_for,seed_book


def cluster_seeds(left,right):
    x=np.asarray(left,dtype=float)
    y=np.asarray(right,dtype=float)
    if x.ndim!=2 or x.shape!=y.shape or not x.shape[0] or not x.shape[1]:
        raise ValueError('Paired seed rows must have matched questions')
    q=100*(x-y).mean(axis=0)
    rng=np.random.default_rng(390730)
    draws=q[rng.integers(0,len(q),size=(6000,len(q)))].mean(axis=1)
    return {'questions':len(q),'seeds':len(x),'mean_delta_pp':float(q.mean()),
            'question_bootstrap_95_pp':np.quantile(draws,[.025,.975]).tolist()}


def read_arm(root,profile,arm):
    path=root/profile/arm/'eval'
    c,s=read_json(path/'contract.json'),read_json(path/'summary.json')
    expected=cells_for(profile,arm)
    planned={f'seed_{seed}/'+(f'greedy_k{k}' if g else f'sample_k{k}'): (seed,k,g) for seed,k,g in expected}
    if (s['status']!='COMPLETE' or c['dev_sha256']!=DEV_SHA or c['locked_loaded']
            or c['enable_lora'] or c['exit_fp32_hook']!=(arm=='joint') or c['device']!=s['device']
            or c['arm']!=arm or c['profile']!=profile or set(s['receipts_sha256'])!=set(planned)
            or digest(path/'contract.json')!=s['contract_sha256']):
        raise ValueError(f'Invalid completed merge contract at {path}')
    if bool(c['overlay_manifest_sha256'])!=(arm!='base'):
        raise ValueError('Missing or unexpected model-overlay manifest hash')
    results={}
    for label,h in s['receipts_sha256'].items():
        p=path/f'{label}.json'
        if digest(p)!=h:
            raise ValueError(f'Unexpected receipt hash {label}')
        r=read_json(p)
        seed,k,_=planned[label]
        coords=[(row['q'],row['slot'],row['seed']) for row in r['rows']]
        if r['preemptions'] or coords!=seed_book(64,k,seed) or r['seed_base']!=seed:
            raise ValueError('No-preemption or RNG schedule violated')
        results[label]=score(r)|{'receipt_sha256':h}
    fixed=None
    if s['fixed_work_sha256']:
        p=path/'fixed_work.json'
        if digest(p)!=s['fixed_work_sha256']:
            raise ValueError('Fixed-work receipt drift')
        fixed=read_json(p)
    return {'metrics':results,'device':c['device'],'overlay':c['overlay_manifest_sha256'],
            'exit_hook':c['exit_fp32_hook'],'fixed_work':fixed,'model_setup_s':c['setup_s']}


def build(root):
    profiles={}
    outcomes={}
    for profile in ('low','k8','k12'):
        bank={arm:read_arm(root,profile,arm) for arm in ARMS if cells_for(profile,arm)}
        if any(a['device']!=bank['base']['device'] for a in bank.values()):
            raise ValueError(f'Matched same-card/profile setup violated for {profile}')
        if 'joint_tail_only' in bank and bank['joint_tail_only']['overlay']!=bank['joint']['overlay']:
            raise ValueError('Component ablation does not use the same merged tail')
        profiles[profile]=bank
        contrasts={}
        for arm,row in bank.items():
            if arm=='base':
                continue
            for label,m in row['metrics'].items():
                ref=bank['base']['metrics'][label]
                contrasts[f'{arm}/{label}_vs_base']=paired(m['correctness'],ref['correctness'])
        for arm in ('last2','full'):
            k=4 if profile=='low' else 8
            if profile!='k12':
                labels=[f'seed_{seed}/sample_k{k}' for seed in (PRIMARY,SECOND)]
                contrasts[f'{arm}/k{k}_two_seed_mean_vs_base']=cluster_seeds(
                    [bank[arm]['metrics'][key]['correctness'] for key in labels],
                    [bank['base']['metrics'][key]['correctness'] for key in labels])
        for label,row in bank['last2']['metrics'].items():
            contrasts[f'last2/{label}_vs_full']=paired(row['correctness'],bank['full']['metrics'][label]['correctness'])
        if profile!='k12':
            k=4 if profile=='low' else 8
            labels=[f'seed_{seed}/sample_k{k}' for seed in (PRIMARY,SECOND)]
            contrasts[f'last2/k{k}_two_seed_mean_vs_full']=cluster_seeds(
                [bank['last2']['metrics'][key]['correctness'] for key in labels],
                [bank['full']['metrics'][key]['correctness'] for key in labels])
        if 'joint_tail_only' in bank:
            for label,r in bank['joint_tail_only']['metrics'].items():
                contrasts[f'joint/{label}_vs_same_tail']=paired(bank['joint']['metrics'][label]['correctness'],r['correctness'])
        outcomes[profile]=contrasts
    a=profiles['k8']['base']['fixed_work']; b=profiles['k8']['last2']['fixed_work']
    if len(a)!=3 or len(b)!=3 or any(x['preemptions'] or x['generated_tokens']!=16384 for x in a+b):
        raise ValueError('Fixed workload comparison inconsistent')
    med0=median(x['service_wall_s'] for x in a); med1=median(x['service_wall_s'] for x in b)
    ref=profiles['k8']['base']['metrics'][f'seed_{PRIMARY}/sample_k12']
    last=profiles['k8']['last2']['metrics'][f'seed_{PRIMARY}/sample_k8']
    return {'status':'COMPLETE','profiles':profiles,'paired_quality':outcomes,
            'same_card_last2_k8_vs_base_k12':paired(last['correctness'],ref['correctness'])|{
                'last2_wall_s':last['wall_s'],'base_wall_s':ref['wall_s'],'relative_wall_saving':1-last['wall_s']/ref['wall_s']},
            'fixed_work':{'base_median_s':med0,'last2_median_s':med1,'relative_wall_delta':med1/med0-1,
                          'repetitions':3,'tokens_per_repetition':16384}}


def markdown(x):
    lines=['# Turn39-A · static merge and depth comparison','',
           'The two decoders use separate seed streams on the same 64 questions. For seed-pooled intervals, the resampling unit is the question.',
           'Each profile uses a single physical RTX 3090. All published cells report zero preemptions.','']
    for profile,bank in x['profiles'].items():
        lines += [f'## {profile} · {bank["base"]["device"]["gpu_uuid"]}','',
                  '| Seed / depth | Arm | Normalized | Strict | Coverage | Repeated outputs | Cap | Seconds |',
                  '|---|---|---:|---:|---:|---:|---:|---:|']
        for arm,entry in bank.items():
            for name,m in entry['metrics'].items():
                lines.append(f"| {name} | {arm} | {m['accuracy_pct']:.2f}% | {m['strict_pct']:.2f}% | "
                             f"{m['coverage_pct']:.2f}% | {m['repetitions']} | {m['truncated_count']} | {m['wall_s']:.2f} |")
        lines.append('')
    f=x['fixed_work']
    lines.append(f"Equal work, unscored median: Base {f['base_median_s']:.3f}s, merged Last2 {f['last2_median_s']:.3f}s. "
                 'Each observation contains exactly 16,384 generated tokens.')
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    result=build(a.root)
    atomic_json(a.out/'audit.json',result)
    (a.out/'audit.md').write_text(markdown(result))
