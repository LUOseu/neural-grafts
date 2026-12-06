#!/usr/bin/env python3
"""Recover a matched fork experiment from the exact archived first wave."""

import argparse
import math
from pathlib import Path
from shutil import copyfile
from time import perf_counter

from blackbox_factorial import paired
from formal_discovery import atomic_json, digest, read_json
from level5_gated_fork_turn35 import make_offers, score_arm
from level5_probability_fork_turn36 import (
    ARMS, SUPPORT_N, ProbabilityEngine, certainty_tie_winner, panel_questions, probability_jobs,
)
from level5_synthesis_race import bucket, decision, plurality

REPLAY_ORDER = ('gated_random_pos_fork','gated_entropy_fork','gated_resample')


def measured_head_s(receipt):
    phase = receipt['first_phase']
    times = [phase['generation_s'],phase['readout_s']]
    if any(not math.isfinite(t) or t<0 for t in times) or times[0]==0:
        raise ValueError('Invalid archived measurements for the shared head')
    return sum(times)


def check_origins(progress, results):
    if (progress['status']!='RUNNING' or progress['arm']!='gated_random_pos_fork'
            or progress['done']!=['base_k12','gated_resample'] or set(results)!=set(progress['done'])):
        raise ValueError('Recovery requires exactly the two completed pre-stop arms')


def load_source(args, ids):
    src = args.source/'race'
    protocol = src/'protocol.json'
    partial = src/'partial.json'
    if (digest(protocol)!=args.expected_protocol or digest(partial)!=args.expected_partial
            or (args.source/'exit_code').read_text().strip()!='1'):
        raise ValueError('Original failed attempt does not match the recovery contract')
    old = read_json(protocol)
    if old['question_ids']!=ids or old['locked_loaded']:
        raise ValueError('Original 184-question cohort differs')
    first_batch = read_json(partial)
    check_origins(read_json(src/'progress.json'),first_batch['arms'])
    old_native, old_resample = (src/'arms'/f'{arm}.json' for arm in ('base_k12','gated_resample'))
    for arm,path in (('base_k12',old_native),('gated_resample',old_resample)):
        if digest(path)!=first_batch['arms'][arm]['receipt_sha256']:
            raise ValueError(f'Original arm receipt hash mismatch for {arm}')
    stop = next((line.strip() for line in (args.source/'worker.log').read_text().splitlines()
                 if 'do not share the exact same first wave' in line and '[rank0]: ValueError:' in line),None)
    if stop is None or "{'tokens': 392, 'answers': 242, 'total': 736}" not in stop:
        raise ValueError('Original mismatch must be verified from the live worker log')
    return src,old,first_batch,old_native,old_resample


def run(args):
    panel = panel_questions(args.support,args.dev)
    src,old,prior,old_native,old_resample = load_source(args,[q['source_row_id'] for q in panel])
    from token_telemetry_turn36 import __file__ as hook
    if digest(hook)!=old['hook_sha256'] or args.out.exists():
        raise ValueError('Recovery must pin the original hook and write to a new directory')
    original = read_json(old_resample)
    first = original['first']
    charge = measured_head_s(original)
    if len(first)!=len(panel) or any([(r['q'],r['slot']) for r in bank]!=[(q,i) for i in range(4)]
                                     for q,bank in enumerate(first)):
        raise ValueError('Canonical head is not exactly four archived rows per question')
    if [q['source_row_id'] for q in original['outcomes']]!=old['question_ids']:
        raise ValueError('Canonical score rows differ from the frozen receipt order')
    recovery = {'source_protocol_sha256':args.expected_protocol,'source_partial_sha256':args.expected_partial,
                'source_native_receipt_sha256':digest(old_native),'source_live_resample_receipt_sha256':digest(old_resample),
                'source_live_resample_wall_s':original['wall_s'],'original_head_wall_s':charge,
                'source_root':args.source.name,
                'failed_first_wave_parity':{'tokens':392,'answers':242,'total':736},
                'suffix_cache':'cold at arm start, APC enabled within suffix'}
    protocol = old|{'runner_sha256':digest(__file__),'parent_runner_sha256':old['runner_sha256'],'recovery':recovery,
                   'arm_order':['base_k12',*REPLAY_ORDER],
                   'time_scope':'Same card original standalone native anchor. Each paired policy reuses the exact archived Base4 bank. Standalone suffix measured after a cache reset with APC within the suffix. Pooled GPU-h charges the sum of archived head generation+readout and measured cold suffix. This is not a contiguous live warm-APC service measurement.'}
    atomic_json(args.out/'protocol.json',protocol)
    copyfile(src/'smoke.json',args.out/'smoke.json')
    arms_dir = args.out/'arms'
    arms_dir.mkdir()
    copyfile(old_native,arms_dir/'base_k12.json')
    results = {'base_k12':prior['arms']['base_k12']}
    engine = ProbabilityEngine(args.model,[{k:r[k] for k in ('messages','problem')} for r in panel])
    if engine.metadata!=prior['device'] or any(row['prompt_token_ids']!=engine.base[q]
                                              for q,rows in enumerate(first) for row in rows):
        raise ValueError('Recovery model prompt or same-card engine fingerprint differs')
    random_slots = None
    for arm in REPLAY_ORDER:
        atomic_json(args.out/'progress.json',{'status':'RUNNING','arm':arm,'done':list(results)})
        engine.reset_prefix()
        start = perf_counter()
        offers = []
        for q,head in enumerate(first):
            if decision(head):
                continue
            if arm=='gated_resample':
                offers.extend(make_offers({q:engine.base[q]},range(4,16)))
            else:
                policy = 'random' if arm=='gated_random_pos_fork' else 'entropy'
                offers.extend(probability_jobs(q,engine.base[q],head,engine.special,engine.vocab_size,policy))
        if arm!='gated_resample':
            slots = [(j['q'],j['slot'],j['fork_at'] is not None) for j in offers]
            if arm=='gated_random_pos_fork':
                random_slots = slots
            elif slots!=random_slots:
                raise ValueError('Replayed position policies did not use exactly the same real/fallback slots')
        flat,stats = engine.dispatch(offers,parents=first)
        tail = bucket(flat,len(panel))
        winners = [plurality([*a,*b]) for a,b in zip(first,tail)]
        ties = [certainty_tie_winner([*a,*b]) for a,b in zip(first,tail)]
        suffix_wall = perf_counter()-start
        wall = charge+suffix_wall
        outcomes = score_arm(panel,first,tail,winners)
        for q,(outcome,head,more,tie) in enumerate(zip(outcomes,first,tail,ties)):
            outcome.update(panel='support' if q<SUPPORT_N else 'dev',certainty_winner=tie,
                           certainty_correct=any(r['answer']==tie and r['correct'] for r in (*head,*more)))
        # Keep the original fields of the canonical bank byte-equivalent in semantic JSON structure.
        parity = {'tokens':0,'answers':0,'total':sum(map(len,first))}
        path = arms_dir/f'{arm}.json'
        atomic_json(path,{'arm':arm,'first':first,'second':tail,'outcomes':outcomes,
                          'first_phase':original['first_phase'],'second_phase':stats,
                          'first_wave_parity':parity,'wall_s':wall,'original_head_wall_s':charge,
                          'standalone_suffix_wall_s':suffix_wall})
        n = len(panel)
        flags = [o['correct'] for o in outcomes]
        results[arm] = {'acc':100*sum(flags)/n,'strict_acc':100*sum(o['strict_correct'] for o in outcomes)/n,
                        'certainty_acc':100*sum(o['certainty_correct'] for o in outcomes)/n,
                        'coverage':100*sum(o['covered'] for o in outcomes)/n,
                        'first_uncovered':sum(not o['first_covered'] for o in outcomes),
                        'novel_candidates':sum(o['novel_candidate'] for o in outcomes),
                        'novel_winners':sum(o['novel_winner'] for o in outcomes),
                        'wall_s':wall,'gpu_h':wall/3600,'original_head_wall_s':charge,'standalone_suffix_wall_s':suffix_wall,
                        'generated_tokens':original['first_phase']['generated_tokens']+stats['generated_tokens'],
                        'first_phase':original['first_phase'],'second_phase':stats,'first_wave_parity':parity,
                        'retired':sum(not b for b in tail),'real_forks':sum(r['fork_at'] is not None for r in flat),
                        'receipt_sha256':digest(path),'winner_flags':flags}
        atomic_json(args.out/'partial.json',{'device':engine.metadata,'arms':results})
        print(f"{arm} COMPLETE score {results[arm]['acc']:.2f} cover {results[arm]['coverage']:.2f} suffix {suffix_wall:.2f}s",flush=True)
    comparisons = {arm:{ref:paired(result['winner_flags'],results[ref]['winner_flags'])|{
                        'relative_wall_saving':1-result['wall_s']/results[ref]['wall_s']}
                       for ref in ARMS if ref!=arm} for arm,result in results.items()}
    atomic_json(args.out/'summary.json',{'status':'COMPLETE','device':engine.metadata,'arms':results,'comparisons':comparisons,
                                        'model_load_s':engine.setup_seconds,'warmup_s':engine.warmup_seconds,
                                        'protocol_sha256':digest(args.out/'protocol.json'),
                                        'smoke_sha256':digest(args.out/'smoke.json')})
    atomic_json(args.out/'progress.json',{'status':'COMPLETE','done':list(results)})


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('model','support','dev','source','out'):
        p.add_argument(f'--{arg}',type=Path,required=True)
    p.add_argument('--expected-protocol',required=True)
    p.add_argument('--expected-partial',required=True)
    run(p.parse_args())
