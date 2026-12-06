#!/usr/bin/env python3
"""Recompute the Turn38 Countdown dev64 ledger with the pinned author judge."""

from collections import Counter, defaultdict
import argparse
import importlib.util
from math import comb, isclose
from pathlib import Path
import re
from statistics import median

from blackbox_factorial import paired
from formal_discovery import atomic_json,digest,read_json
from turn38_countdown import HERE, GPU_UUID, MODES, OFFICIAL_REWARD_SHA, SEED, SLAB, score_bank


RUN=HERE/'gpu_runs/method_sprint/bks/turn38_countdown'
SOURCE=HERE/'gpu_runs/method_sprint/turn38_countdown_source'
REWARD=HERE/'official_baseline_checkouts/RandOpt/utils/reward_score/countdown.py'


def paired_outcomes(left,right,ids):
    result=paired(left,right)
    wins,losses=result['rescued'],result['lost']; n=wins+losses
    return result|{'two_sided_exact_p':min(1.,2*sum(comb(n,k) for k in range(min(wins,losses)+1))/2**n),
                   'rescued_ids':[i for i,a,b in zip(ids,left,right) if a and not b],
                   'lost_ids':[i for i,a,b in zip(ids,left,right) if b and not a]}


def official_scoring(path):
    if digest(path)!=OFFICIAL_REWARD_SHA:
        raise ValueError('Independent auditor requires exact author RandOpt e4c7c293 Countdown validator bytes')
    spec=importlib.util.spec_from_file_location('author_countdown_validation',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def whitespace_sensitivity(official,text,question):
    last=None
    for m in re.finditer(r'<answer>(.*?)</answer>',text,re.DOTALL):
        last=m
    if last is None:
        return False
    adjusted=text[:last.start(1)]+last[1].strip()+text[last.end(1):]
    return official.is_answer_correct(adjusted,question)


def read_arm(run,label,mode,k,stamp,dev,official):
    path=run/'arms'/label/f'{mode}.json'
    if digest(path)!=stamp['receipt_sha256']:
        raise ValueError('A native evaluation receipt changed')
    rec=read_json(path); rows=rec['rows']
    if (rec['status']!='COMPLETE' or rec['arm']!=label or rec['mode']!=mode or rec['native_scheduler']['preemptions']!=0
            or rec['native_scheduler']['max_sequences_observed']>SLAB or rec['native_scheduler']['scheduler_steps']<=0
            or len(rows)!=64*k or not isclose(rec['service_wall_s'],stamp['service_wall_s'])):
        raise ValueError('Nonconservative native batch or mismatched receipt summary')
    groups=defaultdict(list)
    expected=[(q,slot,SEED+4096*slot+q) for q in range(64) for slot in range(k)]
    if [(r['q'],r['slot'],r['seed']) for r in rows]!=expected:
        raise ValueError('Native Countdown arm lost common q/slot seed identity')
    for row in rows:
        q=row['q']; truth=dev[q]
        if (row['source_row_id']!=truth['source_row_id'] or row['tokens']!=len(row['token_ids'])
                or official.is_answer_correct(row['text'],truth)!=row['official_correct']):
            raise ValueError('Committed completion or independently recomputed official predicate differs')
        groups[q].append(row)
    per_q=[]
    for q in range(64):
        derived=score_bank(groups[q]); saved=rec['questions'][q]
        if any(saved[key]!=value for key,value in derived.items()):
            raise ValueError('Archived majority/verify-first outcome changed in independent replay')
        representative=next((row for row in groups[q] if row['answer'] and row['answer']==derived['winner']),None)
        per_q.append(saved|{'official_plurality_representative_correct':bool(representative and representative['official_correct']),
                 'author_whitespace_trimmed_coverage_diagnostic':any(row['official_correct'] or whitespace_sensitivity(
                     official,row['text'],dev[q]) for row in groups[q]),
                 'selected_representative_slot':representative['slot'] if representative is not None else None,
                 'valid_tagged_answers':sum(row['format_valid'] for row in groups[q]),
                 'votable_answers':sum(bool(row['answer']) for row in groups[q]),
                 'truncated_tickets':sum(row['finish_reason']=='length' for row in groups[q])})
    tokens=sum(q['tokens'] for q in rows)
    if tokens!=rec['generated_tokens'] or tokens!=stamp['generated_tokens']:
        raise ValueError('Committed generated tokens do not sum to the measured arm totals')
    return {'questions':per_q,'official_verified_coverage':sum(q['official_verified_coverage'] for q in per_q)/64,
            'author_whitespace_trimmed_coverage_diagnostic':sum(q['author_whitespace_trimmed_coverage_diagnostic'] for q in per_q)/64,
            'official_plurality_representative_accuracy':sum(q['official_plurality_representative_correct'] for q in per_q)/64,
            'archival_plurality_accuracy':sum(q['winner_correct'] for q in per_q)/64,
            'archival_coverage':sum(q['coverage'] for q in per_q)/64,
            'official_verify_first_calls_offline':sum(q['official_verify_first_calls'] for q in per_q)/64,
            'official_verify_first_tokens_offline':sum(q['official_verify_first_tokens'] for q in per_q),
            'truncated_tickets':sum(q['truncated_tickets'] for q in per_q),
            'truncated_without_answer_tags':sum(row['finish_reason']=='length' and not row['format_valid'] for row in rows),
            'truncated_but_author_verified':sum(row['finish_reason']=='length' and row['official_correct'] for row in rows),
            'formatted_tickets':sum(q['valid_tagged_answers'] for q in per_q),
            'votable_tickets':sum(q['votable_answers'] for q in per_q),
            'ordinary_generation_wall_s':rec['service_wall_s'],'ordinary_generation_tokens':tokens,
            'zero_preemptions_observed':True,'native_scheduler':rec['native_scheduler'],'receipt_sha256':stamp['receipt_sha256'],
            'raw_identity':[(r['q'],r['slot'],r['seed'],r['token_ids'],r['answer'],r['official_correct']) for r in rows]}


def audit(run,source,reward):
    ledger=read_json(run/'summary.json'); config=read_json(run/'eval_contract.json'); fit=read_json(run/'training.json')
    if (ledger['status']!='COMPLETE' or digest(run/'eval_contract.json')!=ledger['eval_contract_sha256']
            or digest(run/'training.json')!=ledger['training_sha256']
            or digest(run/'exit_countdown.pt')!=fit['checkpoint_sha256'] or config['checkpoint_sha256']!=fit['checkpoint_sha256']
            or digest(source/'dev64.json')!=config['dev_sha256'] or digest(source/'support_pairs.json')!=fit['source_sha256']
            or config['test_used'] or fit['dev_opened_during_training'] or config['gpu_uuid']!=GPU_UUID):
        raise ValueError('Track C evaluation/train/holdout source and checkpoint need exact independent identities')
    bank=read_json(source/'support_pairs.json'); dev=read_json(source/'dev64.json')['dev']; ids=[q['source_row_id'] for q in dev]
    if set(ids)&set(bank['support_source_ids']) or len(ids)!=64:
        raise ValueError('Support and held-out development IDs overlap')
    official=official_scoring(reward)
    pins=source/'remote_release_pins.sha256'
    release={line.split()[1]:line.split()[0] for line in pins.read_text().splitlines()}
    expected={'turn38_countdown.py':HERE/'turn38_countdown.py','turn38_countdown_bks_job.sh':HERE/'turn38_countdown_bks_job.sh',
              'turn38_ln_dpo.py':HERE/'turn38_ln_dpo.py','turn37_exit_heads.py':HERE/'turn37_exit_heads.py',
              'turn37_exit_heads_v2.py':HERE/'turn37_exit_heads_v2.py',
              'cache_turn37_exit_features.py':HERE/'cache_turn37_exit_features.py','official_countdown_reward.py':reward,
              'support_pairs.json':source/'support_pairs.json','dev64.json':source/'dev64.json'}
    if release!={name:digest(path) for name,path in expected.items()}:
        raise ValueError('Mirrored remote Track C release does not match the audited source and frozen data')
    qmap={r['q']:r for r in bank['questions']}
    disagreement=[]
    for event in fit['official_disagreements_excluded']:
        row=qmap[event['q']]; a,b=event['pair']; slots={t['member']:t for t in row['tickets']}
        pos,neg=(slots[index] for index in (a,b))
        actual=[official.is_answer_correct(t['text'],row['puzzle']) for t in (pos,neg)]
        if actual==[True,False]: raise ValueError('An allegedly disagreeing pair is valid under the author verifier')
        disagreement.append({'support_q':row['q'],'pair':[a,b],'archival_pair_labels':[pos['correct'],neg['correct']],
                             'official_pair_labels':actual,'author_after_inner_whitespace_trim':[
                                 whitespace_sensitivity(official,t['text'],row['puzzle']) for t in (pos,neg)]})
    final_gaps=[]
    for row in bank['questions']:
        slots={t['member']:t for t in row['tickets']}
        for a,b in row['pairs']:
            pos,neg=slots[a],slots[b]
            if official.is_answer_correct(pos['text'],row['puzzle']) and not official.is_answer_correct(neg['text'],row['puzzle']):
                final_gaps.append(pos['tokens']-neg['tokens'])
    if len(final_gaps)!=fit['train']['pairs']:
        raise ValueError('Author-admissible training pair count differs from the optimizer ledger')
    gaps={'median_absolute_tokens':median(map(abs,final_gaps)),'chosen_longer':sum(d>0 for d in final_gaps),
          'chosen_shorter':sum(d<0 for d in final_gaps),'chosen_equal':sum(d==0 for d in final_gaps),
          'mean_chosen_minus_rejected':sum(final_gaps)/len(final_gaps)}
    metrics={}
    for mode,k,_ in MODES:
        arms={label:read_arm(run,label,mode,k,ledger['rows'][mode]['arms'][label],dev,official)
              for label in ('base','exit_ln_dpo')}
        x,y=(arms[name]['questions'] for name in ('exit_ln_dpo','base'))
        a,b=(arms[name].pop('raw_identity') for name in ('exit_ln_dpo','base'))
        identity={'tickets':len(a),'same_tokens':sum(left[3]==right[3] for left,right in zip(a,b)),
                  'same_voted_answer':sum(left[4]==right[4] for left,right in zip(a,b)),
                  'same_official_correctness':sum(left[5]==right[5] for left,right in zip(a,b))}
        metrics[mode]={'arms':arms,'paired_same_seed_draw_identity':identity,
                'paired_exit_minus_base':{field:paired_outcomes([q[field] for q in x],
                [q[field] for q in y],ids) for field in ('winner_correct','official_verified_coverage',
                    'official_plurality_representative_correct','author_whitespace_trimmed_coverage_diagnostic')}}
    return {'status':'COMPLETE','scope':'Countdown fixed support and dev64 only; no locked/test sampling',
            'source_train_sha256':fit['source_sha256'],'source_dev_sha256':config['dev_sha256'],
            'runner_summary_sha256':digest(run/'summary.json'),'official_scoring_source_sha256':OFFICIAL_REWARD_SHA,
            'remote_release_sha256':digest(pins),'remote_release_sources':release,'auditor_sha256':digest(__file__),
            'gpu_uuid':config['gpu_uuid'],'fit':fit,'audited_exclusions':disagreement,'retained_pair_length_gaps':gaps,'modes':metrics,
            'measured_setup_wall_s':ledger['setup_wall_s']}


def render(r):
    lines=['# Turn38 · Countdown length-normalized exit DPO','',
           f"The active rank-32 exit trained one fixed pass over {r['fit']['train']['questions']} support questions and "
           f"{r['fit']['train']['pairs']} length-nearest same-question pairs that satisfy the pinned author judge. "
           f"{len(r['audited_exclusions'])} archival candidate pairs disagreed with that judge and were omitted.",'',
           f"Trimming only whitespace inside the last answer tag restores the intended official pair labels for "
           f"{sum(x['author_after_inner_whitespace_trim']==[True,False] for x in r['audited_exclusions'])} of those omitted pairs. "
           'The timed run uses the unmodified author validator.','',
           f"The retained chosen completions were shorter in {r['retained_pair_length_gaps']['chosen_shorter']} pairs and longer "
           f"in {r['retained_pair_length_gaps']['chosen_longer']}, with median absolute length gap "
           f"{r['retained_pair_length_gaps']['median_absolute_tokens']} tokens. The objective uses mean log-ratio per completion.",'',
           f"The sampled support forward KL after training was {r['fit']['in_sample_output_kl']['mean_nats']:.5f} nats. "
           'This is an in-sample magnitude diagnostic.','',
           '| Arm | Mode | Archival plurality | Author-verified plurality representative | Author verify-first | Generated tokens | Actual GPU-s | Native preemptions |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for mode,d in r['modes'].items():
        for name,c in d['arms'].items():
            lines.append(f"| {name} | {mode} | {100*c['archival_plurality_accuracy']:.2f}% | "
                         f"{100*c['official_plurality_representative_accuracy']:.2f}% | {100*c['official_verified_coverage']:.2f}% | "
                         f"{c['ordinary_generation_tokens']:,} | {c['ordinary_generation_wall_s']:.2f} | {c['native_scheduler']['preemptions']} |")
    lines+=['','| Mode | Author verify-first exit minus Base [question-paired 95% CI] | Gains / losses |',
            '|---|---:|---:|']
    for mode,d in r['modes'].items():
        v=d['paired_exit_minus_base']['official_verified_coverage'];lo,hi=v['paired_bootstrap_95_pp']
        lines.append(f"| {mode} | {v['accuracy_delta_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}] pp | {v['rescued']} / {v['lost']} |")
    lines+=['','| Mode | Base verify-first calls / tokens | Exit verify-first calls / tokens |',
            '|---|---:|---:|']
    for mode,d in r['modes'].items():
        a,b=(d['arms'][name] for name in ('base','exit_ln_dpo'))
        lines.append(f"| {mode} | {a['official_verify_first_calls_offline']:.2f} / {a['official_verify_first_tokens_offline']:,} | "
                     f"{b['official_verify_first_calls_offline']:.2f} / {b['official_verify_first_tokens_offline']:,} |")
    lines+=['','Author verify-first and representative verification replay complete archived ballots. The measured '
            'GPU-s charge the native full-ballot generation and decoding of each arm, with all observed '
            'scheduler preemptions checked. No online verifier stop was timed.']
    return '\n'.join(lines)+'\n'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=RUN);p.add_argument('--source',type=Path,default=SOURCE)
    p.add_argument('--official',type=Path,default=REWARD)
    args=p.parse_args();result=audit(args.run,args.source,args.official)
    atomic_json(args.run/'audited_summary.json',result)
    tmp=args.run/'RESULT.tmp';tmp.write_text(render(result));tmp.replace(args.run/'RESULT.md')


if __name__=='__main__':main()
