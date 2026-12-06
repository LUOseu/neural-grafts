#!/usr/bin/env python3
"""Recompute tail summaries and finite-bank four-position sensitivity without GPU."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from formal_discovery import atomic_json, digest, read_json


def summarize_bank(bank, rng, draws=4000):
    by_question=defaultdict(list)
    for row in bank['position_rows']:
        by_question[int(row['q'])].append(row['kl'])
    sizes={len(q) for q in by_question.values()}
    if len(by_question)!=64 or len(sizes)!=1 or min(sizes)<4:
        raise ValueError('Expected a complete dense question-balanced position bank')
    estimates=np.zeros(draws)
    qmeans=[]
    for q in sorted(by_question):
        values=np.asarray(by_question[q],dtype=float)
        keys=rng.random((draws,len(values)))
        chosen=np.argpartition(keys,3,axis=1)[:,:4]
        estimates+=values[chosen].mean(axis=1)/len(by_question)
        qmeans.append(float(values.mean()))
    rows=bank['position_rows']
    kl_mass=sum(row['kl'] for row in rows)
    flipped_mass=sum(row['kl'] for row in rows if row['argmax_flip'])
    return {'tail':bank['tail'],'entropy_kl_pearson':bank['entropy_kl_pearson'],
            'positions_per_question':min(sizes),
            'fraction_kl_mass_on_argmax_flip_positions':flipped_mass/kl_mass if kl_mass else 0.,
            'kl':bank['base_to_deep_kl'],'argmax_flips':bank['argmax_flips'],
            'four_of_32_conditional_sd':float(estimates.std(ddof=1)),
            'four_of_32_conditional_95':np.quantile(estimates,[.025,.975]).tolist(),
            'four_of_32_outside_target_band_fraction':float(np.mean((estimates<.015)|(estimates>.025))),
            'q_mean_kl':qmeans}


def main():
    root=Path(__file__).resolve().parent/'gpu_runs/method_sprint'
    result={}
    for label,version,role in (('residual','v5','residual'),('lora','v5','lora'),
                               ('residual_v6','v6','residual'),('residual_v7','v7','residual')):
        path=root/'a6000'/f'level5_dev_{version}'/role/'teacher_dense_audit.json'
        if not path.is_file():
            continue
        data=read_json(path)
        rng=np.random.default_rng(77852)
        result[label]={name:summarize_bank(bank,rng) for name,bank in data['banks'].items()} | {
            'receipt_sha256':digest(path),'measurement_wall_s':data['measurement_wall_s'],
            'trunk_forwards':data['trunk_forwards'],'trajectories':data['trajectories']}
        group_deltas = np.asarray(result[label]['audit']['q_mean_kl']) - np.asarray(result[label]['fit']['q_mean_kl'])
        sampled = rng.integers(0, len(group_deltas), (4000, len(group_deltas)))
        result[label]['audit_minus_fit_paired_question_95'] = np.quantile(
            group_deltas[sampled].mean(axis=1), [.025, .975]).tolist()
    if result:
        atomic_json(root/'level5_dense_kl_report.json',{'roles':result,'scope':
          'Per-question four-position conditional resamples on fixed trajectories; not a standard error for unseen questions or a replay of V4 different slots.'})
    print('Audited roles:',list(result))


if __name__=='__main__':
    main()
