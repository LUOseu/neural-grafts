#!/usr/bin/env python3
"""Immutable shared-prefix and paired continuation ledgers for the MATH L5 dev comparison."""

import fcntl
from pathlib import Path
import time

import numpy as np

from blackbox_factorial import paired
from contrastive_spectral import grouped_vote
from formal_discovery import atomic_json, digest, read_json
from math_pilot_data import grade

CAP = 2048
SECOND_BUDGET = 4096
STREAMS = {'shared': 660, 'second': 661}


def score_callback(text, question):
    scored = grade(text, question)
    return scored['normalized_key'], scored['normalized_correct'], float(scored['normalized_correct'])


def _safe_grade(value, question, grade_fn):
    labels = grade_fn(value['text'], question)
    if value['budget_abstention']:
        labels = labels | {'strict_answer':'', 'strict_correct':False,
                           'normalized_key':'', 'normalized_correct':False}
    return value | labels | {'answer':labels['normalized_key'], 'correct':labels['normalized_correct'],
                             'outcomes': {'2048': labels | {'pre_boxed_step': value.get('pre_boxed_step')}}}


def _skip(q, slot):
    return {'q':q, 'member':slot, 'text':'', 'token_ids':[], 'tokens':0, 'prompt_tokens':0,
            'finish_reason':'pooled_budget_exhausted', 'dispatched':False, 'budget_abstention':False,
            'answer':'', 'correct':False, 'strict_answer':'', 'strict_correct':False,
            'normalized_key':'', 'normalized_correct':False,
            'outcomes': {'2048': {'pre_boxed_step':None}}}


def _check_block(record, wanted, allowances):
    if record['requests'] != [[m,q,cap] for (m,q),cap in zip(wanted,allowances)]:
        raise ValueError('Requested receipt differs from the frozen dispatch plan')
    if [(r['member'],r['q']) for r in record['rows']] != wanted:
        raise ValueError('Receipt changed ticket identity or order')
    for row, cap in zip(record['rows'], allowances):
        if not 1 <= row['tokens'] <= cap or len(row['token_ids']) != row['tokens']:
            raise ValueError('Unexpected emitted quantity in a continuation receipt')


def run_stage(runtime, panel, questions, out, *, action=None, action_sha256, stage,
              manifest_sha256, ingress=16, cap=CAP, budget=None, slots=4, temperature=.6,
              grade_fn=grade, runtime_provenance=None, frozen_test_manifest_sha256=None):
    """Generate one full stage. No GPU dispatch happens without an immutable receipt schedule."""
    test_authorized = panel == 'test' and frozen_test_manifest_sha256 and frozen_test_manifest_sha256 == manifest_sha256
    if stage not in STREAMS or not (panel in ('support', 'dev') or test_authorized) or not questions:
        raise ValueError('Expected a known stage and a nonempty support, dev, or hash-authorized test panel')
    if action is None:
        action = {}
    if not action_sha256 or not manifest_sha256:
        raise ValueError('Freeze prompt-panel and action identities before generating')
    active_actions = [action]*slots if isinstance(action,dict) else list(action)
    temps = [float(temperature)]*slots if np.ndim(temperature)==0 else list(map(float,temperature))
    if len(active_actions)!=slots or len(temps)!=slots or not all(isinstance(item,dict) for item in active_actions):
        raise ValueError('Exactly one action and temperature are required per slot')
    if stage=='shared':
        if any(active_actions):
            raise ValueError('Shared first stage must use frozen Base')
        if budget is not None and budget!=slots*cap:
            raise ValueError('Shared stage has its own per-ballot caps')
        budget=slots*cap
    elif budget is None:
        budget=SECOND_BUDGET
    ids=[question['source_row_id'] for question in questions]
    if (min(cap,budget,slots,ingress)<1 or len(ids)!=len(set(ids))
            or not np.isfinite(temps).all() or min(temps)<0):
        raise ValueError('Invalid generation panel or token/sampling policy')
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    config={'panel':panel, 'stage':stage, 'source_row_ids':ids, 'manifest_sha256':manifest_sha256,
            'action_sha256':action_sha256, 'temperature':temps, 'seed':runtime.contract['seed'],
            'stream':STREAMS[stage], 'per_ticket_cap':cap, 'pooled_cap':budget, 'slots':slots, 'ingress':ingress,
            'judge_sha256':digest(Path(__file__).with_name('math_pilot_data.py')),
            'runner_sha256':digest(Path(__file__)), 'runtime_provenance':runtime_provenance or {},
            'certainty_scope':'Mean pre-box self-certainty. Feature capture uses the same layer and sites for all arms.'}
    path=out/'contract.json'
    with (out/'stage.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if path.is_file() and read_json(path)!=config:
            raise ValueError('Existing stage contract changed')
        if not path.is_file():
            atomic_json(path,config)
        return _drive_stage(runtime,panel,questions,out,config,active_actions,grade_fn)


def _drive_stage(runtime, panel, questions, out, config, actions, grade_fn):
    cap,budget,slots,ingress=(config[key] for key in ('per_ticket_cap','pooled_cap','slots','ingress'))
    n=len(questions)
    spent=[0]*n
    bank=[[] for _ in questions]
    hashes, forward_s, score_s = {}, 0., 0.
    summary_path=out/'summary.json'
    previous=read_json(summary_path) if summary_path.is_file() else None
    stored=out/'receipts'
    feature_keys=[f'l{runtime.layers[0]}_pre_boxed']
    for slot,action in enumerate(actions):
        for batch,start in enumerate(range(0,n,ingress)):
            qpool=range(start,min(start+ingress,n))
            requested=[(slot,q) for q in qpool if spent[q]<budget]
            allowances=[min(cap,budget-spent[q]) for _,q in requested]
            key=f'{slot:02d}_{batch:04d}.json'
            path=stored/key
            if previous and (not path.is_file() or
                             previous['receipt_sha256'].get(key) != digest(path)):
                raise ValueError(f'Completed stage receipt changed after validation: {path}')
            if not path.is_file():
                elapsed=grading=0.
                rows=[]
                if requested:
                    tick=time.perf_counter()
                    rows,_=runtime.generate(panel,requested,temperature=config['temperature'][slot],
                            stream=config['stream'],max_tokens=cap,ticket_caps=allowances,
                            feature_keys=feature_keys,**action)
                    elapsed=time.perf_counter()-tick
                    if [(r['member'],r['q']) for r in rows]!=requested:
                        raise ValueError('Generation changed ticket identity or order')
                    tick=time.perf_counter()
                    rows=[_safe_grade(r | {'dispatched':True,'allowance':allow,
                        'budget_abstention':allow<cap and r['tokens']==allow and r['finish_reason']=='length'},
                        questions[r['q']],grade_fn) for r,allow in zip(rows,allowances)]
                    grading=time.perf_counter()-tick
                record={'requests':[[m,q,allow] for (m,q),allow in zip(requested,allowances)],'rows':rows,
                        'generation_wall_s':elapsed,'grading_wall_s':grading}
                _check_block(record,requested,allowances)
                atomic_json(path,record)
            record=read_json(path)
            _check_block(record,requested,allowances)
            hashes[key]=digest(path)
            forward_s+=record['generation_wall_s']
            score_s+=record['grading_wall_s']
            observed={r['q']:r for r in record['rows']}
            for q in qpool:
                row=observed[q] if q in observed else _skip(q,slot)
                bank[q].append(row)
                spent[q]+=row['tokens']
        if not previous:
            atomic_json(out/'progress.json',{'status':'RUNNING','slots_complete':slot+1,'slots_total':slots,
                        'generated_tokens':sum(spent),'offers':sum(row['dispatched'] for rows in bank for row in rows)})
    summary={'status':'COMPLETE','contract_sha256':digest(out/'contract.json'),'receipt_sha256':hashes,
             'stage':config['stage'],'panel':panel,'manifest_sha256':config['manifest_sha256'],
             'source_row_ids':config['source_row_ids'],'generation_wall_s':forward_s,'grading_wall_s':score_s,
             'generated_tokens':sum(spent),'tokens_by_question':spent,
             'offers':sum(row['dispatched'] for rows in bank for row in rows),
             'pool_abstentions':sum(row['budget_abstention'] for rows in bank for row in rows),
             'independent_ticket_length_stops':sum(row['dispatched'] and row['finish_reason']=='length'
                 and not row['budget_abstention'] for rows in bank for row in rows),
             'never_dispatched':sum(not row['dispatched'] for rows in bank for row in rows),
             'max_tokens_per_question':budget, 'per_ticket_cap':cap, 'slots':slots,
             'seed':config['seed'], 'stream':config['stream'], 'ingress':ingress}
    if previous:
        if previous!=summary:
            raise ValueError('Completed stage summary changed after validation')
    else:
        atomic_json(summary_path,summary)
    summary_hash=digest(summary_path)
    atomic_json(out/'progress.json',{'status':'COMPLETE','summary_sha256':summary_hash} | summary)
    return summary | {'questions':bank,'summary_sha256':summary_hash}


def _scores(rows, center, spread):
    raw=np.asarray([[row.get('pre_boxed_self_certainty') for row in group] for group in rows],dtype=float).T
    return np.where(np.isfinite(raw),(raw-center)/spread,0.)


def _vote(rows, key, flag, scores, beta):
    answers=np.asarray([[r[key] for r in group] for group in rows],dtype=object).T
    truth=np.asarray([[r[flag] for r in group] for group in rows],dtype=bool).T
    voted=grouped_vote(answers,truth,scores,beta=beta)
    if voted['flips']:
        raise ArithmeticError('Exact bounded-mass replay changed a fixed-bank winner')
    offered=np.asarray([[r['dispatched'] for r in group] for group in rows],dtype=bool).T
    used=np.arange(len(answers))[:,None]<voted['calls']
    lengths=np.asarray([[r['tokens'] for r in group] for group in rows],dtype=np.int64).T
    wins, coverage=voted['wins'],voted['coverage']
    return {'winner':voted['winner'].tolist(),'winner_correct':wins.tolist(),'coverage':coverage.tolist(),
            'accuracy_pct':float(100*wins.mean()),'coverage_pct':float(100*coverage.mean()),
            'aggregation_loss_pp':float(100*np.mean(coverage&~wins)), 'zero_flip_replay':voted['flips'],
            'replay_slots':voted['calls'].tolist(),
            'replay_mean_calls':float((used&offered).sum(axis=0).mean()),
            'replay_tokens':int(lengths[used].sum()), 'unseen_weight_bound':voted['max_weight']}


def _contrast(left,right,ids):
    accuracy=paired(left['winner_correct'],right['winner_correct'])
    coverage=paired(left['coverage'],right['coverage'])
    return accuracy | {'coverage_delta_pp':coverage['accuracy_delta_pp'],
        'coverage_paired_95_pp':coverage['paired_bootstrap_95_pp'],
        'rescued_winner_ids':[q for q,a,b in zip(ids,left['winner_correct'],right['winner_correct']) if a and not b],
        'lost_winner_ids':[q for q,a,b in zip(ids,left['winner_correct'],right['winner_correct']) if b and not a],
        'rescued_coverage_ids':[q for q,a,b in zip(ids,left['coverage'],right['coverage']) if a and not b],
        'lost_coverage_ids':[q for q,a,b in zip(ids,left['coverage'],right['coverage']) if b and not a]}


def compare_second(shared, base_second, treated_second, *, beta=.5, certainty_center_scale=None):
    """Compare all actions on the common 4-slot bank. Secondary certainty never chooses an action."""
    for other in (base_second,treated_second):
        if (other['manifest_sha256']!=shared['manifest_sha256'] or other['panel']!=shared['panel']
                or other['source_row_ids']!=shared['source_row_ids'] or other['stage']!='second'):
            raise ValueError('Two-stage metrics require the same frozen ordered panel')
    budget_fields = ('max_tokens_per_question','per_ticket_cap','slots','seed','stream','ingress')
    if any(base_second[key] != treated_second[key] for key in budget_fields):
        raise ValueError('The two suffix arms must use matched frozen budget and ticket seeds')
    if any(shared[key] != base_second[key] for key in ('per_ticket_cap','seed','ingress')):
        raise ValueError('The shared first stage must use the same per-ticket cap, seed and ingress')
    if shared['stage']!='shared' or not np.isfinite(beta) or beta<0:
        raise ValueError('Malformed common first stage or certainty weighting')
    firsts=shared['questions']
    initial=[r.get('pre_boxed_self_certainty') for group in firsts for r in group]
    initial=np.asarray(initial,dtype=float)
    valid=initial[np.isfinite(initial)]
    if certainty_center_scale is None:
        center=float(valid.mean()) if valid.size else 0.
        spread=max(float(valid.std()),1e-6) if valid.size else 1.
        provenance='unlabeled shared base first-stage ballots'
    else:
        center,spread=map(float,certainty_center_scale)
        if not np.isfinite([center,spread]).all() or spread<=0:
            raise ValueError('Expected a finite frozen center and a positive scale')
        provenance='provided frozen support calibration'
    methods={'normalized_uniform':('normalized_key','normalized_correct',0.),
             'official_uniform':('strict_answer','strict_correct',0.),
             'normalized_certainty':('normalized_key','normalized_correct',float(beta))}
    initial_results={name:_vote(firsts,key,flag,_scores(firsts,center,spread),gain)
                     for name,(key,flag,gain) in methods.items()}
    result={}
    ids=shared['source_row_ids']
    for label,record in (('base',base_second),('treated',treated_second)):
        rows=[left+right for left,right in zip(firsts,record['questions'])]
        scores=_scores(rows,center,spread)
        result[label]={name:_vote(rows,key,flag,scores,gain) for name,(key,flag,gain) in methods.items()}
        for name in methods:
            cell=result[label][name]
            baseline=initial_results[name]['coverage']
            cell['newly_covered_after_shared_ids']=[q for q,a,b in zip(ids,cell['coverage'],baseline) if a and not b]
        result[label]['cost']={'shared_generated_tokens':shared['generated_tokens'],
            'second_generated_tokens':record['generated_tokens'],'second_generation_wall_s':record['generation_wall_s'],
            'second_offers':record['offers'],'second_pool_abstentions':record['pool_abstentions'],
            'second_independent_ticket_length_stops':record['independent_ticket_length_stops'],
            'second_never_dispatched':record['never_dispatched']}
    result['initial']=initial_results
    result['comparison']={name:_contrast(result['treated'][name],result['base'][name],ids) for name in methods}
    result['calibration']={'center':center,'scale':spread,'beta':beta,'source':provenance,'counts_are_replay':True}
    result['source_summary_sha256']={name:cell['summary_sha256'] for name,cell in
                                    (('shared',shared),('base',base_second),('treated',treated_second))}
    return result
