#!/usr/bin/env python3
"""CPU audit of held-out MATH L5 exit-head and PEFT generation receipts."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from math import comb, fsum, isclose, isfinite
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from blackbox_factorial import paired
from formal_discovery import atomic_json,digest,read_json
from math_pilot_audit import bootstrap


HERE = Path(__file__).resolve().parent
RUNS = HERE/'gpu_runs/method_sprint/bks'
DEV_SHA = 'bda5613b0630e6fd7f628c74ce886e8d85c21700d58daf2fcee31daf830d806e'
SUPPORT_SHA = '733ca0c554e9e446dd0eb5c9c0e4163e1d717df941309eaacbe4f4637b4319d5'
SUPPORT_TICKETS_SHA = '6c22467186b17a4ccbad80d1d49eefb598972b3b9ec2b0f7042c2b316a5a7a4a'
DEFAULT_CUTOFFS = (256,512,1024,2048)
BASELINE = 'base'
TRAINED = ('rank0_rft','exit_rft','dpo','entropy_dpo','peft')
SCORED = (BASELINE,'rank0_rft','dpo','peft')
NEUTRAL_EXCLUSIONS = ('exit_rft','entropy_dpo')
BASE_MODES = ('greedy_k1','sample_k1','sample_k4','sample_k8','sample_k12')
TRAINED_MODES = BASE_MODES[:3]


def vote(bank, kind):
    flag = 'correct' if kind=='normalized' else 'strict_correct'
    key = 'answer' if kind=='normalized' else 'strict_answer'
    counts, correctness = Counter(), {}
    for row in bank:
        answer,right = row[key],row[flag]
        if not isinstance(answer,str) or type(right) is not bool or (not answer and right):
            raise ValueError(f'{kind} correct ballot needs a nonempty answer key and a boolean score')
        if answer:
            if correctness.setdefault(answer,right)!=right:
                raise ValueError(f'{kind} answer group has inconsistent correctness')
            counts[answer]+=1
    win, mass = counts.most_common(1)[0] if counts else ('',0)
    return {'winner':win,'correct':bool(correctness.get(win)), 'covered':any(correctness.values()),
            'voteable_tickets':sum(counts.values()),'plurality_mass':mass,
            'co_leaders':[answer for answer,count in counts.items() if count==mass]}


def question_votes(rows,cap,*,cutoffs=DEFAULT_CUTOFFS):
    if not rows or type(cap) is not int or cap<1:
        raise ValueError('A question must have a nonempty ticket bank and a positive cap')
    rows=sorted(rows,key=lambda row:row['slot'])
    if [row['slot'] for row in rows]!=list(range(len(rows))):
        raise ValueError('Question ballots must be a complete chronological slot bank')
    for row in rows:
        if row['tokens']!=len(row['token_ids']) or not 0<=row['tokens']<=cap:
            raise ValueError('Recorded token length must equal the committed completion within the cap')
        if row['tokens']==0 and (row['finish_reason']!='stop' or row['answer'] or row['strict_answer']):
            raise ValueError('An empty native completion must be a naturally stopped abstention')
        if row['finish_reason']=='length' and row['tokens']!=cap:
            raise ValueError('A capped response must use its complete frozen token allowance')
    regular = {name:vote(rows,name) for name in ('normalized','strict')}
    deadline = {}
    for cutoff in cutoffs:
        completed = [r for r in rows if r['finish_reason']!='length' and r['tokens']<=cutoff]
        deadline[str(cutoff)] = {'natural_completed_plurality':{name:vote(completed,name) for name in regular},
                                 'natural_completed_tickets':len(completed),
                                 'normalized_offline_correct_candidate_completed':any(x['correct'] for x in completed)}
    result = regular | {'ticket_count':len(rows),'normalized_format_tickets':regular['normalized']['voteable_tickets'],
                     'strict_format_tickets':regular['strict']['voteable_tickets'],
                     'generated_tokens':sum(row['tokens'] for row in rows),
                     'at_cap_tickets':sum(row['tokens']==cap for row in rows),
                     'length_cutoff_tickets':sum(row['finish_reason']=='length' for row in rows),
                     'normalized_correct_length_cutoff_tickets':sum(row['finish_reason']=='length' and row['correct'] for row in rows),
                     'natural_correct_by_budget':{k:d['normalized_offline_correct_candidate_completed'] for k,d in deadline.items()},
                     'budget_endpoints':deadline}
    return result


def aggregate_percent(total,denominator):
    return 100*total/denominator if denominator else None


def metrics(questions):
    n,tickets = len(questions),sum(q['ticket_count'] for q in questions)
    if not n:
        raise ValueError('Cannot summarize an empty evaluation panel')
    out = {'questions':n,'tickets':tickets,'generation_tokens':sum(q['generated_tokens'] for q in questions),
           'mean_generated_tokens_per_question':fsum(q['generated_tokens'] for q in questions)/n,
           'strict_nonempty_ballot_pct':aggregate_percent(sum(q['strict_format_tickets'] for q in questions),tickets),
           'normalized_nonempty_ballot_pct':aggregate_percent(sum(q['normalized_format_tickets'] for q in questions),tickets),
           'at_cap_ballot_pct':aggregate_percent(sum(q['at_cap_tickets'] for q in questions),tickets),
           'length_cutoff_ballot_pct':aggregate_percent(sum(q['length_cutoff_tickets'] for q in questions),tickets),
           'questions_any_length_cutoff':sum(bool(q['length_cutoff_tickets']) for q in questions),
           'cutoff_correct_normalized_ballots':sum(q['normalized_correct_length_cutoff_tickets'] for q in questions)}
    out['mean_generated_tokens_per_ballot'] = out['generation_tokens']/tickets
    for name in ('normalized','strict'):
        out[f'{name}_correct_questions'] = sum(q[name]['correct'] for q in questions)
        out[f'{name}_covered_questions'] = sum(q[name]['covered'] for q in questions)
        out[f'{name}_accuracy_pct'] = aggregate_percent(out[f'{name}_correct_questions'],n)
        out[f'{name}_coverage_pct'] = aggregate_percent(out[f'{name}_covered_questions'],n)
        out[f'{name}_questions_no_parseable_vote'] = sum(not q[name]['winner'] for q in questions)
        out[f'{name}_questions_with_plurality_tie'] = sum(len(q[name]['co_leaders'])>1 for q in questions)
    budget={}
    for cutoff in questions[0]['budget_endpoints']:
        values = [q['budget_endpoints'][cutoff] for q in questions]
        conditional = {'normalized_any_correct_natural_completion_pct':aggregate_percent(sum(x['normalized_offline_correct_candidate_completed'] for x in values),n),
                       'natural_completed_ballots_pct':aggregate_percent(sum(x['natural_completed_tickets'] for x in values),tickets)}
        for kind in ('normalized','strict'):
            for name,flag in (('accuracy','correct'),('coverage','covered')):
                conditional[f'{kind}_natural_completed_plurality_{name}_pct']=aggregate_percent(
                    sum(x['natural_completed_plurality'][kind][flag] for x in values),n)
        budget[cutoff]=conditional
    return out | {'budget_endpoints':budget}


def paired_outcome(left,right,ids):
    result=paired(left,right)
    wins,losses=result['rescued'],result['lost']; n=wins+losses
    return result | {'rescued_ids':[q for q,a,b in zip(ids,left,right) if a and not b],
                     'lost_ids':[q for q,a,b in zip(ids,left,right) if b and not a],
                     'two_sided_exact_p':min(1.,2*sum(comb(n,i) for i in range(min(wins,losses)+1))/2**n)}


def paired_tokens(left,right,ids):
    tokens=[a['generated_tokens']-b['generated_tokens'] for a,b in zip(left,right)]
    return {'questions':len(ids),'question_ids':ids,'mean_token_delta':fsum(tokens)/len(tokens) if tokens else None,
            'paired_bootstrap_95_token_delta':bootstrap(tokens) if len(tokens)>1 else None,
            'per_question_delta':dict(zip(ids,tokens))}


def compare_modes(left,right,ids):
    if len(left)!=len(right) or not ids or len(ids)!=len(left) or len(ids)!=len(set(ids)):
        raise ValueError('Paired results must use the same complete set and ordering of distinct questions')
    scores = {}
    for kind in ('normalized','strict'):
        for variable,label in (('correct','accuracy'),('covered','coverage')):
            scores[f'{kind}_{label}']=paired_outcome([q[kind][variable] for q in left],
                                             [q[kind][variable] for q in right],ids)
    both = [q for q,(a,b) in enumerate(zip(left,right)) if a['normalized']['correct'] and b['normalized']['correct']]
    return scores | {'questions':len(ids),
                     'normalized_winner_exact_match_questions':sum(a['normalized']['winner']==b['normalized']['winner'] for a,b in zip(left,right)),
                     'normalized_correctness_exact_match_questions':sum(a['normalized']['correct']==b['normalized']['correct'] for a,b in zip(left,right)),
                     'unconditional_efficiency':paired_tokens(left,right,ids),
                     'both_normalized_correct_efficiency':paired_tokens([left[q] for q in both],[right[q] for q in both],[ids[q] for q in both])}


SUPPORT_BANK_SHA = '37df2e3830da765c319a0953b97eb63a19f3aed85363415fa251fd3b876bcc8b'
SUPPORT_BANK_PATH = HERE/'gpu_runs/method_sprint/turn37_data/turn37_support_bank.json'
SUPPORT_TICKETS_PATH = RUNS/'math_l5_probability_fork_turn36_bks/race/arms/base_k12.json'
DEFAULT_RUN = RUNS/'turn37_exit_native_deveval/eval'
EXIT_TRAIN = RUNS/'turn37_exit_fit'
PEFT_TRAIN = RUNS/'turn37_peft_fit'


def isolated_questions(path, panel, checksum, count):
    if digest(path)!=checksum:
        raise ValueError(f'Unexpected frozen {panel} SHA before opening it')
    source=read_json(path)
    if set(source)!={panel,'provenance'} or len(source[panel])!=count:
        raise ValueError(f'Expected an isolated frozen ordered {panel} export')
    rows=source[panel]; ids=[row['source_row_id'] for row in rows]
    if len(set(ids))!=count or any(row['level']!=5 for row in rows):
        raise ValueError(f'{panel} records must be disjoint, unique MATH L5 questions')
    return rows


def support_lineage(bank_path, source_path, support_path, dev_rows):
    from math_pilot_data import problem_key

    originals=isolated_questions(support_path,'support',SUPPORT_SHA,120)
    sup_ids={row['source_row_id'] for row in originals}
    if sup_ids & {row['source_row_id'] for row in dev_rows}:
        raise ValueError('Training question IDs overlap the frozen evaluation panel')
    if {problem_key(row['problem']) for row in originals} & {problem_key(row['problem']) for row in dev_rows}:
        raise ValueError('A normalized problem stem overlaps between support and evaluation')
    if digest(bank_path)!=SUPPORT_BANK_SHA or digest(source_path)!=SUPPORT_TICKETS_SHA:
        raise ValueError('Unexpected training bank or original support trajectory hash')
    bank,source=read_json(bank_path),read_json(source_path)
    p=bank['protocol']; qrows=bank['questions']
    if (p.get('locked_test_opened') is not False or p.get('training_dev_records')!=0
            or p.get('source_receipt_sha256')!=SUPPORT_TICKETS_SHA or p.get('support_sha256')!=SUPPORT_SHA
            or len(qrows)!=120 or Counter(q['split'] for q in qrows)!={'fit':96,'calibration':24}):
        raise ValueError('Training support bank lost its frozen fit/calibration and isolation contract')
    evidence={name:{'questions':0,'paired_questions':0,'pairs':0,'pair_gaps':[],'positive_tickets':0,
                   'negative_tickets':0,'strict_both_true_pairs':0,'normalized_correct_length_cutoff_tickets':0}
              for name in ('fit','calibration')}
    for q,(before,source_group,row) in enumerate(zip(originals,source['first'][:120],qrows)):
        wanted=before['source_row_id']
        if (row['q']!=q or row['source_row_id']!=wanted or source['outcomes'][q]['source_row_id']!=wanted
                or source['outcomes'][q]['panel']!='support' or len(source_group)!=12 or len(row['tickets'])!=12):
            raise ValueError('Packed adaptation training questions differ from the declared 120-source prefix')
        for slot,(r,s) in enumerate(zip(row['tickets'],source_group)):
            if r['slot']!=slot or s['slot']!=slot or s['prompt_token_ids']!=row['prompt_token_ids'] or any(
                    r[k]!=s[k] for k in ('token_ids','answer','correct','strict_correct','finish_reason')):
                raise ValueError('Packed trajectory changed model token identity, formatting, or correctness')
        eligible=[t for t in row['tickets'] if t['answer'] and t['finish_reason']=='stop' and len(t['token_ids'])<=1536]
        pool = {(a['slot'],b['slot']):abs(len(a['token_ids'])-len(b['token_ids']))
                for a in eligible for b in eligible if a['correct'] and not b['correct']}
        want=[]
        while pool and len(want)<2:
            left,right=min(pool,key=lambda pair:(pool[pair],pair))
            want.append([left,right]); pool={pair:gap for pair,gap in pool.items() if left not in pair and right not in pair}
        if row['pairs']!=want:
            raise ValueError('Positive/wrong same-question pairs differ from frozen greedy nearest, without replacement')
        m=evidence[row['split']]; m['questions']+=1; m['paired_questions']+=bool(want); m['pairs']+=len(want)
        m['positive_tickets']+=sum(t['correct'] for t in row['tickets'])
        m['negative_tickets']+=sum(not t['correct'] for t in row['tickets'])
        m['normalized_correct_length_cutoff_tickets']+=sum(t['correct'] and t['finish_reason']=='length' for t in row['tickets'])
        for left,right in want:
            a,b=row['tickets'][left],row['tickets'][right]
            m['pair_gaps'].append(len(a['token_ids'])-len(b['token_ids']))
            m['strict_both_true_pairs']+=a['strict_correct'] and b['strict_correct']
    for m in evidence.values():
        gaps=m.pop('pair_gaps'); m['median_absolute_length_gap']=float(np.median(np.abs(gaps))) if gaps else None
        m['min_max_signed_length_gap']=[min(gaps),max(gaps)] if gaps else None
        m['positive_longer_pairs']=sum(x>0 for x in gaps); m['positive_shorter_pairs']=sum(x<0 for x in gaps)
    return {'support_manifest_sha256':SUPPORT_SHA,'support_bank_sha256':SUPPORT_BANK_SHA,
            'source_receipt_sha256':SUPPORT_TICKETS_SHA,'fit_calibration':evidence,
            'paired_questions':sum(x['paired_questions'] for x in evidence.values()),
            'matched_pairs':sum(x['pairs'] for x in evidence.values()),
            'holdout_normalized_problem_stem_overlap':0,'holdout_id_overlap':0,
            'documented_train_sources':'First 120 source-question groups of the original 184-condition native K12 receipt.'}


def decode_mode(token):
    arm,mode=token.removeprefix('arms/').removesuffix('.json').split('/')
    if arm not in (BASELINE,*TRAINED) or mode not in (BASE_MODES if arm==BASELINE else TRAINED_MODES):
        raise ValueError(f'Unexpected arm/mode in the frozen generation inventory: {token}')
    return arm,mode


def read_bank(path,stamp,arm,mode,ids,cap):
    if digest(path)!=stamp['receipt_sha256']:
        raise ValueError(f'Generation receipt could not be authenticated: {path}')
    record=read_json(path)
    slots=int(mode.split('_k',1)[1]); groups=defaultdict(list)
    if record.get('question_count')!=len(ids) or len(record['rows'])!=len(ids)*slots:
        raise ValueError(f'{arm}/{mode} has an incomplete question-by-draw panel')
    for row in record['rows']:
        q=row['q']
        if type(q) is not int or not 0<=q<len(ids) or row['source_row_id']!=ids[q] or row['slot'] not in range(slots):
            raise ValueError(f'Output was not generated on the frozen question/draw coordinates: {path}')
        groups[q].append(row)
    raw=[sorted(groups[q],key=lambda row:row['slot']) for q in range(len(ids))]
    reduced=[question_votes(rows,cap,cutoffs=tuple(x for x in DEFAULT_CUTOFFS if x<=cap)) for rows in raw]
    totals=metrics(reduced)
    if record['generated_tokens']!=totals['generation_tokens']:
        raise ValueError(f'Generated token bank failed the persisted count: {path}')
    wall=record.get('service_wall_s')
    if wall is not None and (not isfinite(wall) or wall<=0):
        raise ValueError(f'Invalid elapsed execution measurement: {path}')
    if wall is not None and stamp.get('service_wall_s',wall)!=wall:
        raise ValueError(f'Receipt wall and arm inventory disagree: {path}')
    return {'logistics':{'receipt_sha256':stamp['receipt_sha256'],'service_wall_s':wall,
                         'native_batch_gpu_h':wall/3600 if wall is not None else None,
                         'generated_token_per_service_s':totals['generation_tokens']/wall if wall else None},
            'questions':reduced,'totals':totals,'raw':raw,'record':record}


def verify_replay(child,parent):
    for a,b in zip(child,parent):
        if len(a)>len(b) or [(r['slot'],r['seed'],r['token_ids'],r['answer'],r['correct']) for r in a]!=[
                (r['slot'],r['seed'],r['token_ids'],r['answer'],r['correct']) for r in b[:len(a)]]:
            raise ValueError('Labeled sampled K1 or K8 prefix is not the identical larger-bank replay')


GPU_UUID = 'GPU-dc3a1e64-31d9-7119-f292-487343d1fa33'
DECODE_SEED = 370633


def read_arm(run,arm,ids):
    root=run/'arms'/arm
    contract_path=root/'contract.json'
    summary_path=root/'summary.json'
    summary=read_json(summary_path); contract=read_json(contract_path)
    device=summary['device']
    if (summary.get('status')!='COMPLETE' or summary.get('arm')!=arm or contract.get('arm')!=arm
            or digest(contract_path)!=summary['contract_sha256'] or contract.get('dev_sha256')!=DEV_SHA
            or contract.get('locked_loaded') is not False or contract.get('seed')!=DECODE_SEED
            or contract.get('grade_excluded_from_service_wall') is not True or device['gpu_uuid']!=GPU_UUID
            or device['max_tokens']!=2048 or device['temperature']!=.6 or device['top_p']!=.95):
        raise ValueError(f'{arm} is outside the declared no-locked dev64 HF hardware or sampling protocol')
    modes=contract['k_modes']
    inventory=set(modes)|({'sample_k1'} if 'sample_k4' in modes else set())
    if inventory!=set(summary['receipt_sha256']):
        raise ValueError(f'{arm} mode inventory and final SHA receipt table disagree')
    if not {'greedy_k1','sample_k4'}<=inventory:
        raise ValueError(f'{arm} omitted an independent required baseline/adapter generation mode')
    complete={}
    for mode,checksum in summary['receipt_sha256'].items():
        decode_mode(f'{arm}/{mode}')
        complete[mode]=read_bank(root/f'{mode}.json',{'receipt_sha256':checksum},arm,mode,ids,device['max_tokens'])
    for mode,archive in complete.items():
        row=archive['record']
        if row['arm']!=arm or row['mode']!=mode or type(row.get('replay')) is not bool:
            raise ValueError(f'Cached or live receipt has a mismatched arm or mode identity: {arm}/{mode}')
        replay=row['replay']
        if mode=='sample_k1' and contract.get('sample_k1')=='independent' and replay:
            raise ValueError('Declared independent K1 sampling cannot be a replay')
        if replay:
            if mode not in ('sample_k1','sample_k4','sample_k8'):
                raise ValueError('Only documented sampled vote prefixes may reuse a larger arm receipt')
            source=row['source_mode']
            if (source not in complete or not source.startswith('sample_k') or int(source.split('_k')[1])<=int(mode.split('_k')[1])
                    or row['source_sha256']!=complete[source]['logistics']['receipt_sha256']
                    or any(row[k] is not None for k in ('service_wall_s','generation_wall_s','grading_wall_s'))):
                raise ValueError('A first-slot replay cannot have independent engine or grading timings')
            verify_replay(archive['raw'],complete[source]['raw'])
        else:
            times=[row['service_wall_s'],row['generation_wall_s'],row['grading_wall_s']]
            if any(t is None or t<0 or not isfinite(t) for t in times) or not times[0]>=times[1]>0:
                raise ValueError('Measured service, generation and scoring clocks are inconsistent')
        for r in row['rows']:
            if r['seed']!=DECODE_SEED+4096*r['slot']+r['q']:
                raise ValueError('Live draw/replay seed differs from the frozen common q/slot random stream')
            if 'strict_format' in r and r['strict_format']!=bool(r['strict_answer']):
                raise ValueError('Strict formatting counter differs from archived parser')
        stats = archive['logistics']
        stats['generation_wall_s']=row['generation_wall_s']
        stats['offline_grading_wall_s']=row['grading_wall_s']
        stats['mode_scope']='same-bank prefix replay' if replay else 'independently generated same-card native batch'
        stats['source_mode']=row.get('source_mode')
        stats['source_sha256']=row.get('source_sha256')
        has_boxed=[r.get('has_boxed') for r in row['rows']]
        if all(type(x) is bool for x in has_boxed):
            archive['totals']['boxed_syntactic_nonempty_ballot_pct']=100*sum(has_boxed)/len(has_boxed)
    smoke_metadata=None
    if device.get('vllm_engine')=='V0':
        path=run/'preflight'/f'{arm}_gpu1.json'
        smoke_metadata=read_json(path)
        if (smoke_metadata.get('status')!='PASS' or smoke_metadata.get('no_test_access') is not True
                or smoke_metadata['model']!=device or smoke_metadata['logit_rows_checks']<=0
                or {m['greedy'] for m in smoke_metadata['modes']}!={True,False}
                or any(m['identical_sequences']!=8 for m in smoke_metadata['modes'])):
            raise ValueError('Native zero-update parity did not pass on the actual evaluation GPU/runtime')
        smoke_metadata=smoke_metadata|{'sha256':digest(path)}
    return {'contract':contract, 'device':device,'setup_s':summary['setup_s'], 'warmup_s':summary.get('warmup_s'),
            'native_zero_parity_smoke':smoke_metadata,
            'contract_sha256':summary['contract_sha256'],'summary_sha256':digest(summary_path),'modes':complete}


def comparisons_matrix(banks,ids):
    base=banks.get(BASELINE,{}).get('modes',{})
    comparisons={}
    for index,mode in enumerate(BASE_MODES):
        if mode not in base:
            continue
        later=base[mode]
        for reference in BASE_MODES[:index]:
            if reference not in base:
                continue
            earlier=base[reference]
            common=[left[:len(right)] for left,right in zip(later['raw'],earlier['raw'])]
            comparisons[f'base/{mode}_vs_base/{reference}']=compare_modes(later['questions'],earlier['questions'],ids)|{
                'aligned_prefix_draw_identity':draw_identity(common,earlier['raw'],ids)}
    for arm,modes in banks.items():
        if arm==BASELINE:
            continue
        for mode,left in modes['modes'].items():
            match=base.get(mode)
            if match:
                comparisons[f'{arm}/{mode}_vs_base/{mode}']=compare_modes(left['questions'],match['questions'],ids)|{
                    'aligned_draw_identity':draw_identity(left['raw'],match['raw'],ids)}
            if mode in ('greedy_k1','sample_k1'):
                for ref in ('sample_k4','sample_k8','sample_k12'):
                    if ref in base:
                        comparisons[f'{arm}/{mode}_vs_base/{ref}']=compare_modes(left['questions'],base[ref]['questions'],ids)
    for left,right in (('exit_rft','rank0_rft'),('entropy_dpo','dpo'),('dpo','peft')):
        if left in banks and right in banks:
            l,r=banks[left]['modes'],banks[right]['modes']
            for mode in l.keys() & r.keys():
                comparisons[f'{left}/{mode}_vs_{right}/{mode}']=compare_modes(l[mode]['questions'],r[mode]['questions'],ids)
    return dict(sorted(comparisons.items()))


def draw_identity(left,right,ids):
    rows=[]
    for a,b,qid in zip(left,right,ids):
        if [(x['slot'],x['seed']) for x in a]!=[(x['slot'],x['seed']) for x in b]:
            raise ValueError('Nominally equal-mode direct comparisons must use the same archive q/slot seeds')
        rows.append({'source_row_id':qid,'tickets':len(a),'same_token_ids':sum(x['token_ids']==y['token_ids']
                     for x,y in zip(a,b)),'same_normalized_answers':sum(x['answer']==y['answer'] for x,y in zip(a,b)),
                     'same_normalized_ticket_correctness':sum(x['correct']==y['correct'] for x,y in zip(a,b))})
    return {k:sum(r[k] for r in rows) for k in ('tickets','same_token_ids','same_normalized_answers',
                                                  'same_normalized_ticket_correctness')} | {'per_question':rows}


def training_identity(arm, evaluation, exit_dir, peft_dir):
    contract=evaluation['contract']
    if arm==BASELINE:
        return {'state':'frozen base','trainable_parameters':0}
    if arm=='peft':
        source,stage=peft_dir/'summary.json',peft_dir/'contract.json'
        launch,learned=read_json(stage),read_json(source)
        observed=contract.get('adapter_sha256') or {}
        wanted={k:v for k,v in learned['adapter_sha256'].items() if k.endswith(('.json','.safetensors'))}
        if (launch.get('bank_sha256')!=SUPPORT_BANK_SHA or learned['status']!='COMPLETE'
                or digest(stage)!=learned['contract_sha256'] or observed!=wanted
                or contract.get('training_summary_sha256')!=digest(source)):
            raise ValueError('Measured PEFT evaluation did not load its declared official support-only fit artifact')
        return {'state':'trained adapter','training_summary_sha256':digest(source),'training_contract_sha256':digest(stage),
                'trainable_parameters':learned['trainable_parameters'],'refit_support_kl_gate':learned['refit_kl_in_band'],
                'refit_kl_calibration_prompts_also_in_full_fit':learned['refit_kl_calibration_prompts_also_in_full_fit']}
    source,stage=exit_dir/f'{arm}.json',exit_dir/'training_contract.json'
    launch,learned=read_json(stage),read_json(source)
    summaries={digest(source)}
    if (exit_dir/'summary.json').is_file():
        finished=read_json(exit_dir/'summary.json')
        if (finished.get('training_contract_sha256')==digest(stage)
                and finished.get('checkpoints',{}).get(arm)==learned['checkpoint']):
            summaries.add(digest(exit_dir/'summary.json'))
    if (launch.get('bank_sha256')!=SUPPORT_BANK_SHA or learned['status']!='COMPLETE'
            or contract.get('checkpoint_sha256')!=learned['checkpoint']['sha256']
            or contract.get('training_summary_sha256') not in summaries
            or contract.get('exact_zero_head')!=learned['untrained_fallback']):
        raise ValueError(f'Measured {arm} evaluation did not load its declared support-only checkpoint')
    return {'state':'untrained neutral fallback' if learned['untrained_fallback'] else 'trained adapter',
            'training_receipt_sha256':digest(source),'training_contract_sha256':digest(stage),
            'trainable_parameters':152064 if arm=='rank0_rft' else 32*(3584+152064),
            'selected_on_96_fit_24_calibration':learned['selection_on_96_train_24_calibration'],
            'refit_kl_calibration_prompts_also_in_full_fit':learned['refit_common_kl'],
            'refit_training_cost':learned['refit_120']}


def neutral_storage(root, manifest):
    path=root/manifest['path']
    if digest(path)!=manifest['sha256']:
        raise ValueError('Unchanged zero fallback checkpoint does not match immutable training SHA')
    with ZipFile(path) as bundle:
        names=[name for name in bundle.namelist() if '/data/' in name]
        # Inspect raw known-size storage records without executing the Torch pickle or importing Torch.
        arrays={bundle.getinfo(name).file_size:bundle.read(name) for name in names}
    if len(names)!=2 or set(arrays)!={3584*32*4,32*152064*4} or any(arrays[32*152064*4]):
        raise ValueError('Rank32 neutral checkpoint did not contain an all-zero output factor')
    return {'A_storage_sha256':sha256(arrays[3584*32*4]).hexdigest(),
            'B_all_zero_storage_sha256':sha256(arrays[32*152064*4]).hexdigest()}


def omitted_fallbacks(root):
    config=root/'training_contract.json'; diagnostic=root/'b_zero.json'
    stamp=read_json(config)
    if stamp['bank_sha256']!=SUPPORT_BANK_SHA:
        raise ValueError('Fallback training bank differs from approved isolated support')
    floor=read_json(diagnostic)
    reference=neutral_storage(root,floor['checkpoint'])
    result={}
    for arm in NEUTRAL_EXCLUSIONS:
        path,selection=root/f'{arm}.json',root/f'{arm}_selection.json'
        receipt,select=read_json(path),read_json(selection)
        fields=neutral_storage(root,receipt['checkpoint'])
        if (receipt['status']!='COMPLETE' or receipt['untrained_fallback'] is not True
                or receipt['selection_on_96_train_24_calibration'] is not False
                or select['selected_one_full_pass'] is not False or fields!=reference):
            raise ValueError(f'{arm} omission requires its exact pre-decided neutral fallback')
        result[arm]={'state':'support-rejected, output factor B exactly zero; no dev generation or independent timing',
                     'checkpoint_sha256':receipt['checkpoint']['sha256'],'training_receipt_sha256':digest(path),
                     'selection_sha256':digest(selection),'diagnostic_b0_checkpoint_sha256':floor['checkpoint']['sha256'],
                     'calibration_baseline_objective':select['calibration_baseline'],
                     'calibration_trained_objective':select['calibration_trained'],**fields}
    return result


def analyze(run,dev_manifest,support_manifest,train_bank,source_receipt,exit_dir,peft_dir,*,partial=False):
    dev=isolated_questions(dev_manifest,'dev',DEV_SHA,64)
    ids=[r['source_row_id'] for r in dev]
    lineage=support_lineage(train_bank,source_receipt,support_manifest,dev)
    omitted=omitted_fallbacks(exit_dir)
    if any((run/'arms'/name).exists() for name in NEUTRAL_EXCLUSIONS):
        raise ValueError('Support-rejected flat checkpoints must be scoped separately from scored adaptations')
    pending=[arm for arm in SCORED if not (run/'arms'/arm/'summary.json').is_file()]
    if pending and not partial:
        raise ValueError(f'Waiting for finished receipt sets for {", ".join(pending)}')
    banks={name:read_arm(run,name,ids) for name in SCORED if name not in pending}
    if not banks:
        raise ValueError('No completed native evaluation arm has been mirrored yet')
    provenances={name:{k:v for k,v in arm.items() if k!='modes'} for name,arm in banks.items()}
    adapt={name:training_identity(name,bank,exit_dir,peft_dir) for name,bank in banks.items()}
    metrics_by_arm={name:{mode:{k:v for k,v in b.items() if k not in ('raw','record')}
                     for mode,b in arm['modes'].items()} for name,arm in banks.items()}
    shared=['gpu_uuid','device','torch','transformers','vllm','vllm_engine','lora_runtime','batch','max_num_seqs','max_model_len',
            'temperature','top_p','max_tokens']
    first=next(iter(provenances.values()))['device']
    if first.get('vllm_engine')!='V0' or first.get('vllm')!='0.8.5.post1' or first.get('lora_runtime')!='enabled for every arm':
        raise ValueError('The approved Turn37 main report uses the one dedicated native V0 configuration')
    if any(a['device'].get(k)!=first.get(k) for a in provenances.values() for k in shared):
        raise ValueError('Eval runner identity changed across arms')
    if len({x['contract']['runner_sha256'] for x in provenances.values()})!=1:
        raise ValueError('Comparable arm measurements must use one archived inference runner')
    missing_modes=[f'{arm}/{mode}' for arm,modes in metrics_by_arm.items()
                   for mode in (BASE_MODES if arm==BASELINE else TRAINED_MODES) if mode not in modes]
    return {'status':'IN_PROGRESS' if pending or missing_modes else 'COMPLETE',
            'scope':'64 held-out development questions, one matched native evaluator on BKS GPU1; no locked access',
            'dev_manifest_sha256':DEV_SHA,'analysis_sha256':digest(__file__), 'question_ids':ids,
            'support_lineage':lineage,'arm_provenance':provenances,'adaptation_states':adapt,
            'omitted_exact_zero_arms':omitted,
            'pending_arms':pending,'missing_modes':missing_modes,
            'arms':metrics_by_arm,'question_paired_comparisons':comparisons_matrix(banks,ids),
            'budget_scope':'Natural completions by each deadline, scored at the original terminal response; '
                           'no timed online abort simulation or decoding of unfinished prefixes.'}


def render(result):
    lines=['# Turn37 · MATH Level 5 Dev64 exit-head audit','',
           'The development panel contains 64 questions. Native evaluator timings are same-card, '
           'with model setup and grading reported separately. Any replayed prefix carries no independent timing.','',
           '| Arm / mode | Normalized score / coverage | Strict score / coverage | Strict / normalized format | Length cutoff | Tokens | Service GPU-h |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for arm,modes in result['arms'].items():
        for mode in BASE_MODES:
            if mode not in modes:
                continue
            data=modes[mode]; s=data['totals']; t=data['logistics']['native_batch_gpu_h']
            hours=f'{t:.5f}' if t is not None else 'replay'
            lines.append(f"| `{arm}/{mode}` | {s['normalized_accuracy_pct']:.2f}% / {s['normalized_coverage_pct']:.2f}% | "
                         f"{s['strict_accuracy_pct']:.2f}% / {s['strict_coverage_pct']:.2f}% | "
                         f"{s['strict_nonempty_ballot_pct']:.2f}% / {s['normalized_nonempty_ballot_pct']:.2f}% | "
                         f"{s['length_cutoff_ballot_pct']:.2f}% | {s['generation_tokens']:,} | {hours} |")
    if result['pending_arms'] or result['missing_modes']:
        lines.extend(['', 'Pending arms and modes ' + ', '.join([*result['pending_arms'],*result['missing_modes']]) + '.'])
    fallback = [name for name,x in result['adaptation_states'].items() if x['state']=='untrained neutral fallback']
    if fallback:
        lines.extend(['','Calibration selected a neutral fallback for ' + ', '.join(f'`{name}`' for name in fallback) + '.'])
    omitted=result['omitted_exact_zero_arms']
    lines.extend(['','Excluded after support calibration ' + ', '.join(f'`{name}`' for name in omitted) + '. '
                  'Their output factor B is bytewise zero and matches the fixed B0 diagnostic. No dev generation or '
                  'independent timing is attributed to these checkpoints.'])
    lines.extend(['','## Paired quality','',
                  '| Contrast | Normalized accuracy ∆ pp [95% CI] | Gains / losses | Coverage ∆ pp [95% CI] |',
                  '|---|---:|---:|---:|'])
    for name,pair in result['question_paired_comparisons'].items():
        score=pair['normalized_accuracy']; cov=pair['normalized_coverage']; l,h=score['paired_bootstrap_95_pp']; j,k=cov['paired_bootstrap_95_pp']
        lines.append(f"| `{name}` | {score['accuracy_delta_pp']:+.2f} [{l:+.2f}, {h:+.2f}] | "
                     f"{score['rescued']} / {score['lost']} | {cov['accuracy_delta_pp']:+.2f} [{j:+.2f}, {k:+.2f}] |")
    lines.extend(['','Matched units are questions. The same seed table couples draws where decoding geometry '
                  'permits, with per-arm sampled answers and tokens verified directly. No inference-time '
                  'certificate or locked-test claim is made. Costs characterize this evaluator configuration.','',
                  'The JSON includes unconditional and both-correct token differences and natural-completion '
                  'coverage at fixed cutoffs. The development panel stayed disjoint from the 96/24 calibration '
                  'and full support refit, with 88 selected same-question pairs from 53 mixed support questions.'])
    return '\n'.join(lines)+'\n'


def stable_record(path,value,markdown=False):
    if path.exists():
        current=path.read_text() if markdown else read_json(path)
        if current!=value:
            raise ValueError(f'Immutable evaluation audit differs from {path}')
        return
    if markdown:
        tmp=path.with_suffix('.tmp');tmp.write_text(value);tmp.replace(path)
    else:
        atomic_json(path,value)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=DEFAULT_RUN)
    parser.add_argument('--dev',type=Path,default=HERE/'math_l5_dev64.json')
    parser.add_argument('--support',type=Path,default=HERE/'math_l5_support120.json')
    parser.add_argument('--train-bank',type=Path,default=SUPPORT_BANK_PATH)
    parser.add_argument('--source-receipt',type=Path,default=SUPPORT_TICKETS_PATH)
    parser.add_argument('--exit-train',type=Path,default=EXIT_TRAIN)
    parser.add_argument('--peft-train',type=Path,default=PEFT_TRAIN)
    parser.add_argument('--out',type=Path,default=HERE/'gpu_runs/method_sprint/turn37_exit_audit')
    parser.add_argument('--partial',action='store_true')
    args=parser.parse_args()
    for path in (args.run,args.dev,args.support,args.train_bank,args.source_receipt,args.exit_train,args.peft_train,args.out):
        if 'locked_turn29' in path.resolve().parts:
            raise ValueError('The Turn37 evaluation audit only accepts support and dev inputs')
    if args.run.resolve()==args.out.resolve():
        raise ValueError('Analysis output must be isolated from the immutable generation receipts')
    result=analyze(args.run,args.dev,args.support,args.train_bank,args.source_receipt,
                   args.exit_train,args.peft_train,partial=args.partial)
    if args.partial:
        print(render(result))
    else:
        stable_record(args.out/'summary.json',result)
        stable_record(args.out/'summary.md',render(result),markdown=True)


if __name__=='__main__':
    main()
