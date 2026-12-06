#!/usr/bin/env python3
"""Recompute paired outcomes from the frozen support/dev probability-fork race."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import comb, exp, fsum, isclose, isfinite, log
from pathlib import Path
from statistics import median
import random
import re

from blackbox_factorial import paired
from formal_discovery import atomic_json, digest, read_json
from level5_synthesis_race import decision
from math_pilot_audit import bootstrap


HERE = Path(__file__).resolve().parent
RUNS = HERE/'gpu_runs/method_sprint/bks'
BASE, RANDOM, ENTROPY, NATIVE = ARMS = ('gated_resample','gated_random_pos_fork','gated_entropy_fork','base_k12')
PANEL_SHAS = {'support':'733ca0c554e9e446dd0eb5c9c0e4163e1d717df941309eaacbe4f4637b4319d5',
             'dev':'bda5613b0630e6fd7f628c74ce886e8d85c21700d58daf2fcee31daf830d806e'}
PANEL_SIZES = {'support':120,'dev':64}
DEV_ANCHORS = {12:'prealgebra/train:1141',18:'number_theory/train:343'}
TOKENIZER_SHA = '5e54b4191faeffbfb6bfafd63777795bd9fd83468bd75a2a797e41af3659c520'
FORK_PROTOCOL = {'first_k':4,'second_k':12,'base_k':12,'seed':260601,'random_position_seed':360326,
                 'min_raw_probability':.05,'frozen_positions':[16,256]}
FAILED_PARITY = {'tokens':392,'answers':242,'total':736}


def read_panel(path, panel):
    if digest(path) != PANEL_SHAS[panel]:
        raise ValueError(f'Expected the isolated frozen {panel} manifest SHA before decoding it')
    data = read_json(path)
    rows = data.get(panel, [])
    ids = [row['source_row_id'] for row in rows]
    if (set(data) != {panel,'provenance'} or len(ids) != PANEL_SIZES[panel] or len(set(ids)) != len(ids)
            or any(row['level'] != 5 for row in rows)):
        raise ValueError(f'Invalid frozen MATH Level 5 {panel} panel')
    return rows


def audit_anchor(rows, dev_index):
    index = PANEL_SIZES['support'] + dev_index
    expected = DEV_ANCHORS[dev_index]
    if rows[index]['source_row_id'] != expected:
        raise ValueError(f'Development anchor q{dev_index} no longer identifies {expected}')
    return index, expected


def plurality(rows, *, answer='answer', flag='correct'):
    counts, labels, maxima = Counter(), {}, {}
    for row in rows:
        key, right = row[answer], row[flag]
        if type(right) is not bool or (not key and right):
            raise ValueError('Every correct ballot must carry a nonempty normalized answer')
        if not key:
            continue
        if labels.setdefault(key, right) != right:
            raise ValueError('Normalized answer group contains inconsistent correctness')
        counts[key] += 1
        cert = row.get('pre_boxed_self_certainty')
        if cert is not None and isfinite(cert):
            maxima[key] = max(maxima.get(key,float('-inf')), float(cert))
    largest = max(counts.values(),default=0)
    leaders = [key for key, votes in counts.items() if votes == largest]
    winner = leaders[0] if leaders else ''
    certainty = max(leaders,key=lambda key:maxima.get(key,float('-inf')),default='')
    return {'winner':winner,'correct':bool(labels.get(winner)), 'co_leaders':leaders,
            'certainty_winner':certainty,'certainty_correct':bool(labels.get(certainty)),
            'most_votes':largest,'groups':[{'answer':key,'count':count,'correct':labels[key],
                'best_pre_boxed_certainty':maxima.get(key)} for key,count in counts.items()],
            'covered':any(labels.values()), 'valid_votes':sum(counts.values()),
            'groups_with_score':len(maxima),'co_leaders_with_score':sum(key in maxima for key in leaders),
            'certainty_fallback':len(leaders)>1 and not any(key in maxima for key in leaders)}


def evaluate(head, tail):
    normal = plurality([*head,*tail]); strict = plurality([*head,*tail],answer='strict_answer',flag='strict_correct')
    first_covered = any(t['correct'] for t in head)
    second_covered = any(t['correct'] for t in tail)
    n_correct = sum(t['correct'] for t in tail)
    return normal | {'strict_correct':strict['correct'],'strict_covered':strict['covered'],
                     'first_covered':first_covered,'second_covered':second_covered,
                     'first_correct':plurality(head)['correct'],'first_correct_tickets':sum(t['correct'] for t in head),
                     'second_correct_tickets':n_correct,
                     'novel_candidate':not first_covered and second_covered,
                     'novel_winner':not first_covered and any(t['answer']==normal['winner'] and t['correct'] for t in tail),
                     'novel_certainty_winner':not first_covered and any(t['answer']==normal['certainty_winner'] and t['correct'] for t in tail)}


def cut_suffix(rows, balanced):
    if balanced:
        return [row for row in rows if (row['slot']-4)%3 < 2]
    return rows[:8]


def paired_flags(left, right, ids):
    if len(left)!=len(right) or len(ids)!=len(left) or len(set(ids))!=len(ids):
        raise ValueError('A paired metric requires exactly aligned unique questions')
    if not ids:
        return {'questions':0,'accuracy_delta_pp':None,'paired_bootstrap_95_pp':None,
                'rescued':0,'lost':0,'rescued_ids':[],'lost_ids':[],'two_sided_exact_p':None}
    out = paired(left,right)
    wins, losses = out['rescued'],out['lost']
    n = wins+losses
    return out | {'questions':len(ids), 'rescued_ids':[q for q,a,b in zip(ids,left,right) if a and not b],
                  'lost_ids':[q for q,a,b in zip(ids,left,right) if b and not a],
                  'two_sided_exact_p':min(1.,2*sum(comb(n,k) for k in range(min(wins,losses)+1))/2**n)}


def compare(left, right, ids, *, metrics=('correct','covered')):
    key_names = {'correct':'winner_correctness','covered':'coverage','strict_correct':'strict_correctness',
                 'strict_covered':'strict_coverage','novel_candidate':'novel_candidate','novel_winner':'novel_winner'}
    if len(left)!=len(right) or len(ids)!=len(left) or len(set(ids))!=len(ids):
        raise ValueError('Cannot compare unpaired ballot banks')
    comparatives = {key_names[key]: paired_flags([row[key] for row in left],[row[key] for row in right],ids)
                    for key in metrics}
    discordance = [{'source_row_id':qid,'left_answer':a['winner'],'right_answer':b['winner'],
                    'left_correct':a['correct'],'right_correct':b['correct']}
                   for qid,a,b in zip(ids,left,right) if a['winner'] != b['winner'] or a['correct'] != b['correct']]
    return {'questions':len(ids),'answer_exact_match_questions':sum(a['winner']==b['winner'] for a,b in zip(left,right)),
            'correctness_exact_match_questions':sum(a['correct']==b['correct'] for a,b in zip(left,right)),
            'both_correct':sum(a['correct'] and b['correct'] for a,b in zip(left,right)),
            'both_wrong':sum(not a['correct'] and not b['correct'] for a,b in zip(left,right)),
            'answer_or_correctness_discordance':discordance} | comparatives


def validate_ticket(row, parents):
    ids, inherited = row['token_ids'],row['inherited_token_ids']
    if row['tokens']!=len(ids) or len(ids)+len(inherited) > 2048:
        raise ValueError('Ticket violated frozen generation or total completion cap')
    for field in ('entropy_trace_fp32','certainty_trace_fp32','chosen_raw_logprob_trace_fp32'):
        if field in row and len(row[field])!=len(ids):
            raise ValueError(f'{field} cannot be joined to committed token IDs')
    if row.get('raw_top_logprobs_fp32') is not None and len(row['raw_top_logprobs_fp32'])!=len(ids):
        raise ValueError('The raw Top4 probability tape must align with committed tokens')
    if row['fork_at'] is None:
        if inherited or row['parent_slot'] is not None:
            raise ValueError('Fresh resample was incorrectly charged branch ancestry')
        return
    step = row['fork_at']
    parent = parents.get(row['parent_slot'])
    if type(step) is not int or step < 0 or parent is None or step >= len(parent['token_ids']):
        raise ValueError('Real branch lacks an admissible parent and step')
    pre_box = parent['pre_boxed_step']
    boundary = len(parent['token_ids']) if pre_box is None else pre_box
    if not 16 <= step < min(256,boundary//2):
        raise ValueError('Real branch was outside the frozen early-prefix eligibility window')
    if (len(inherited)!=step+1 or inherited[:-1]!=parent['token_ids'][:step] or inherited[-1]==parent['token_ids'][step]
            or row['prompt_token_ids']!=parent['prompt_token_ids']+inherited):
        raise ValueError('Real fork differs from its recorded exact prefix and forced token')
    raw_top = parent.get('raw_top_token_ids')
    if raw_top and inherited[-1] not in raw_top[step]:
        raise ValueError('Forced branch token was absent from the committed raw Top4')
    forced_lp = row.get('forced_raw_logprob')
    if forced_lp is None or not isfinite(forced_lp) or forced_lp < log(.05):
        raise ValueError('Real branch did not pass the frozen raw probability floor')
    if raw_top and parent.get('raw_top_logprobs_fp32'):
        index = raw_top[step].index(inherited[-1])
        if not isclose(forced_lp,parent['raw_top_logprobs_fp32'][step][index],abs_tol=1e-5):
            raise ValueError('Recorded forced-token probability differs from its parent logit ledger')
    start = row['pre_boxed_step_combined']
    value = row['pre_boxed_self_certainty']
    scores = parent['certainty_trace_fp32'][:len(inherited)]+row['certainty_trace_fp32']
    if (not start and value is not None) or (start and (not 0 < start <= len(scores) or value is None
            or not isclose(value,fsum(scores[:start])/start,abs_tol=1e-7))):
        raise ValueError('Combined pre-box certainty failed inherited-parent and suffix recomputation')


def route(head, tail, arm):
    head4 = head[:4]
    would_retire = decision(head4)
    retired = arm!=NATIVE and would_retire
    branch = [t for t in tail if t['fork_at'] is not None]
    per_parent = Counter(t['parent_slot'] for t in branch)
    distinct = {(t['parent_slot'],tuple(t['inherited_token_ids'])) for t in branch}
    if len(distinct)!=len(branch):
        raise ValueError('Repeated branch from one parent must not occupy two slots')
    native_fallback_slots = [t['slot'] for t in tail if t['fork_at'] is None]
    parent_options = {}
    if arm in (ENTROPY,RANDOM):
        for t in tail:
            owner = (t['slot']-4)//3
            if t.get('planned_parent_slot')!=owner:
                raise ValueError('Actual fork or fresh fallback escaped the fixed three-slot parent allocation')
            if t['fork_at'] is not None:
                pair = [t['eligible_positions'],t['eligible_alternatives']]
                if owner!=t['parent_slot'] or not 0 < pair[0] <= pair[1] or parent_options.setdefault(owner,pair)!=pair:
                    raise ValueError('Legal branch options or planned parent differs across its slots')
        if any(per_parent[parent]!=min(3,options[1]) for parent,options in parent_options.items()):
            raise ValueError('Actual branch count differs from the number of legal alternatives in its parent')
    fork_details, prompts = [], {}
    for row in branch:
        point, owner = row['fork_at'],row['parent_slot']
        trace = head4[owner].get('entropy_trace_fp32')
        fork_details.append({'slot':row['slot'],'parent_slot':owner,'fork_at':point,
                             'forced_token':row['inherited_token_ids'][-1],
                             'forced_raw_logprob':row.get('forced_raw_logprob'),
                             'parent_position_entropy':trace[point] if trace is not None else None})
        prompts.setdefault(tuple(row['prompt_token_ids']),[]).append(row)
    duplicates = [{'slots':[t['slot'] for t in group],'parent_slots':[t['parent_slot'] for t in group],
                   'seeds':[t['seed'] for t in group]} for group in prompts.values() if len(group)>1]
    if any(len(set(group['seeds']))!=len(group['slots']) or len(set(group['parent_slots']))!=len(group['slots'])
           for group in duplicates):
        raise ValueError('Duplicate requests must be across parents and carry distinct RNG seeds')
    return {'agreement_gate':would_retire, 'retired':retired, 'executed_suffix_slots':len(tail),
            'real_forks':len(branch),'fallback_resamples':len(tail)-len(branch) if arm in (ENTROPY,RANDOM) else 0,
            'unique_physical_fork_prompts':len(prompts),'duplicated_fork_request_count':len(branch)-len(prompts),
            'duplicate_prompt_groups':duplicates,
            'nonfork_continuations':len(tail)-len(branch),
            'forks_by_parent':[per_parent[p] for p in range(4)],
            'real_fork_slots':[t['slot'] for t in branch], 'fallback_slots':native_fallback_slots if arm in (ENTROPY,RANDOM) else [],
            'legal_positions_and_alternatives_by_active_parent':{str(p): options for p,options in parent_options.items()},
            'forks':fork_details,'initial_valid_votes':sum(bool(t['answer']) for t in head4),
            'head_prefix_token_count':sum(t['tokens'] for t in head4)}


def read_arm(run, summary, arm, ids, tokenizer, protocol):
    stamp = summary['arms'][arm]
    path = run/'arms'/f'{arm}.json'
    if digest(path)!=stamp['receipt_sha256']:
        raise ValueError(f'Arm receipt SHA mismatch: {arm}')
    data = read_json(path)
    if data['arm']!=arm or any(len(data[k])!=len(ids) for k in ('first','second','outcomes')):
        raise ValueError(f'Expected complete aligned arms on the original support/dev panels: {arm}')
    report, depth, balanced_depth = [], [], []
    totals = Counter()
    for q,(head,tail,record) in enumerate(zip(data['first'],data['second'],data['outcomes'])):
        slots = range(12 if arm==NATIVE else 4)
        if [t['slot'] for t in head]!=list(slots) or record['source_row_id']!=ids[q]:
            raise ValueError(f'Invalid first-wave coordinate or manifest ordering in {arm} q{q}')
        expected = [] if arm==NATIVE or decision(head[:4]) else list(range(4,16))
        if [t['slot'] for t in tail]!=expected or any(t['q']!=q for t in (*head,*tail)):
            raise ValueError(f'Second-wave coordinates contradict the frozen agreement gate in {arm} q{q}')
        parents = {t['slot']:t for t in head[:4]}
        for row in (*head,*tail):
            validate_ticket(row,parents)
            if row['seed']!=request_seed(q,row['slot'],protocol['seed']):
                raise ValueError('Receipt RNG seed disagrees with frozen panel-local dither and slot')
        forecast = route(head,tail,arm)
        forecast['reconstructed_legal_option_sets'] = audit_fork_actions(q,head,tail,arm,tokenizer,protocol)
        if arm in (BASE,NATIVE) and forecast['real_forks']:
            raise ValueError('A no-intervention reference cannot contain generated forks')
        primary = evaluate(head,tail)
        fields = ('winner','correct','covered','strict_correct','certainty_winner','certainty_correct',
                  'first_covered','second_covered','novel_candidate','novel_winner')
        if any(primary[field]!=record[field] for field in fields):
            raise ValueError(f'Offline winner, coverage or strict label differs from archived arm in {arm} q{q}')
        if arm==NATIVE:
            own_prefix_novelty = evaluate(head[:4],head[4:])
            primary['native_own_prefix_novel_candidate'] = own_prefix_novelty['novel_candidate']
            primary['native_own_prefix_novel_winner'] = own_prefix_novelty['novel_winner']
            primary['native_own_first4_correct_tickets'] = own_prefix_novelty['first_correct_tickets']
            primary['native_own_last8_correct_tickets'] = own_prefix_novelty['second_correct_tickets']
        else:
            for balanced,dest in ((False,depth),(True,balanced_depth)):
                chosen = cut_suffix(tail,balanced)
                dest.append(evaluate(head,chosen) | {'source_row_id':ids[q],'q':q,
                            'generated_tokens':sum(t['tokens'] for t in (*head,*chosen))})
        tokens = sum(t['tokens'] for t in (*head,*tail))
        totals.update(generated=tokens, inherited=sum(len(t['inherited_token_ids']) for t in tail),
                      real_forks=forecast['real_forks'],retired=int(forecast['retired']))
        report.append(primary | {'source_row_id':ids[q],'q':q,'route':forecast, 'generated_tokens':tokens,
            'head_coordinates':[{'slot':t['slot'],'seed':t['seed'],'answer':t['answer'],'token_ids':t['token_ids']} for t in head[:4]]})
    if (totals['generated']!=stamp['generated_tokens'] or totals['real_forks']!=stamp['real_forks']
            or not isclose(data['wall_s'],stamp['wall_s']) or not isclose(data['wall_s']/3600,stamp['gpu_h'])
            or ('winner_flags' in stamp and [q['correct'] for q in report]!=stamp['winner_flags'])):
        raise ValueError(f'Pooled wall-time/score/token ledger inconsistency in {arm}')
    cost = {'scope':'Actual pooled run over 184 batched questions; single-card wall × one GPU.',
            'wall_s':data['wall_s'],'gpu_h':stamp['gpu_h'],'generated_tokens':totals['generated'],
            'inherited_tokens':totals['inherited'],'first_phase':data['first_phase'],'second_phase':data['second_phase']}
    if protocol.get('recovery') and arm!=NATIVE:
        cost |= recovery_cost(arm,data,stamp,protocol['recovery'])
    else:
        cost['actual_contiguous_end_to_end_gpu_h'] = stamp['gpu_h']
    suffix_coordinates = [[{k:t[k] for k in ('slot','seed','answer','token_ids')} for t in group]
                          for group in data['second']] if arm==BASE else None
    return {'questions':report,'short':depth,'short_balanced':balanced_depth,'cost':cost,'receipt_sha256':stamp['receipt_sha256'],
            'first_bank_canonical_sha256':canonical_first_hash(data['first']),
            'recorded_first_wave_parity':data['first_wave_parity'],'suffix_coordinates':suffix_coordinates}


def canonical_first_hash(bank):
    checksum = sha256()
    for group in bank:
        checksum.update(json.dumps(group,separators=(',',':'),sort_keys=True,allow_nan=False).encode())
        checksum.update(b'\n')
    return checksum.hexdigest()


def recovery_cost(arm, receipt, stamp, recovery):
    if arm==NATIVE:
        raise ValueError('Copied native K12 does not use staged cost accounting')
    head = recovery['original_head_wall_s']
    suffix = receipt['standalone_suffix_wall_s']
    if (head<=0 or suffix<=0 or not isclose(head,receipt['original_head_wall_s'])
            or not isclose(head,stamp['original_head_wall_s']) or not isclose(suffix,stamp['standalone_suffix_wall_s'])
            or not isclose(head+suffix,receipt['wall_s']) or not isclose(head+suffix,stamp['wall_s'])):
        raise ValueError('Recovered wall must sum measured original head plus actual cold suffix')
    return {'scope':'Accounting sum for measured original shared head and separate measured cold-cache suffix. '
                    'APC is enabled inside each suffix arm. This is not a contiguous end-to-end measurement.',
            'original_head_wall_s':head,'standalone_suffix_wall_s':suffix,
            'standalone_suffix_gpu_h':suffix/3600,'actual_contiguous_end_to_end_gpu_h':None}


def replay_suffix_identity(left, right, ids):
    details = []
    for q,a,b in zip(ids,left,right):
        if [(x['slot'],x['seed']) for x in a]!=[(x['slot'],x['seed']) for x in b]:
            raise ValueError('The original and recovered resample suffix must use the same planned coordinates')
        details.append({'source_row_id':q,'tickets':len(a),
                        'token_mismatches':sum(x['token_ids']!=y['token_ids'] for x,y in zip(a,b)),
                        'answer_mismatches':sum(x['answer']!=y['answer'] for x,y in zip(a,b))})
    return {k:sum(row[k] for row in details) for k in ('tickets','token_mismatches','answer_mismatches')} | {
            'questions':details}


def verify_recovery(original, recovered, ids, tokenizer, contract):
    old_protocol,old_partial = original/'protocol.json', original/'partial.json'
    fail = original.parent/'worker.log'
    original_settings = read_json(old_protocol)
    partial = read_json(old_partial)
    if (digest(old_protocol)!=contract['source_protocol_sha256'] or digest(old_partial)!=contract['source_partial_sha256']
            or original_settings.get('recovery') or original_settings['question_ids']!=ids
            or original_settings.get('locked_loaded') is not False or original_settings['panel_sha256']!=PANEL_SHAS
            or set(partial['arms'])!={NATIVE,BASE}):
        raise ValueError('Recovery did not originate in the two completed original contiguous receipts')
    abort_text = next((line.strip() for line in fail.read_text().splitlines()
                       if 'ValueError: Gated arms do not share the exact same first wave' in line), '')
    parity = re.search(r"'tokens': (\d+), 'answers': (\d+), 'total': (\d+)",abort_text)
    observed = dict(zip(('tokens','answers','total'),map(int,parity.groups()))) if parity else None
    if observed!=FAILED_PARITY or contract['failed_first_wave_parity']!=observed:
        raise ValueError('Recovered provenance must preserve the observed original first-wave failure')
    original_arms = {name:read_arm(original,partial,name,ids,tokenizer,original_settings) for name in (NATIVE,BASE)}
    original_native,live_base = original_arms[NATIVE],original_arms[BASE]
    phase = live_base['cost']['first_phase']
    if (original_native['receipt_sha256']!=contract['source_native_receipt_sha256']
            or recovered[NATIVE]['receipt_sha256']!=original_native['receipt_sha256']
            or live_base['receipt_sha256']!=contract['source_live_resample_receipt_sha256']
            or not isclose(live_base['cost']['wall_s'],contract['source_live_resample_wall_s'])
            or not isclose(phase['generation_s']+phase['readout_s'],contract['original_head_wall_s'])
            or any(recovered[name]['first_bank_canonical_sha256']!=live_base['first_bank_canonical_sha256']
                   for name in ARMS if name!=NATIVE)):
        raise ValueError('Recovery must preserve the exact original native receipt and canonical first bank')
    metrics = ('correct','covered','strict_correct','strict_covered','novel_candidate','novel_winner')
    live_anchors = {str(k):{"full_4plus12":live_base['questions'][q],"prefix_4plus8":live_base['short'][q],
                           'balanced_4plus8':live_base['short_balanced'][q]}
                    for k,name in DEV_ANCHORS.items() if name in ids for q in [ids.index(name)]}
    for item in live_anchors.values():
        item['full_4plus12'] = {k:v for k,v in item['full_4plus12'].items() if k!='head_coordinates'}
    return {'contract':contract,'original_worker_log_sha256':digest(fail),'original_error':abort_text,
            'canonical_first_bank_sha256':live_base['first_bank_canonical_sha256'],
            'original_contiguous_resample':tally(live_base['questions']),
            'original_contiguous_resample_cost':live_base['cost'],
            'original_contiguous_resample_dev_local_anchors':live_anchors,
            'recovered_cold_resample_vs_original_contiguous_suffix_identity':replay_suffix_identity(
                 recovered[BASE]['suffix_coordinates'],live_base['suffix_coordinates'],ids),
            'recovered_cold_resample_vs_original_contiguous':compare(recovered[BASE]['questions'],
                 live_base['questions'],ids,metrics=metrics), 'no_failed_arm_quality_claim':True}


def tally(rows):
    if not rows:
        return {'questions':0}
    return {'questions':len(rows),'accuracy_pct':100*sum(x['correct'] for x in rows)/len(rows),
            'coverage_pct':100*sum(x['covered'] for x in rows)/len(rows),
            'strict_accuracy_pct':100*sum(x['strict_correct'] for x in rows)/len(rows),
            'strict_coverage_pct':100*sum(x['strict_covered'] for x in rows)/len(rows),
            'first_uncovered':sum(not x['first_covered'] for x in rows),
            'novel_candidates':sum(x['novel_candidate'] for x in rows),
            'genuine_novel_winners':sum(x['novel_winner'] for x in rows),
            'novel_candidate_ids':[x['source_row_id'] for x in rows if x['novel_candidate']],
            'genuine_novel_winner_ids':[x['source_row_id'] for x in rows if x['novel_winner']],
            'generated_tokens_in_partition':sum(x['generated_tokens'] for x in rows)}


def within_ties(rows,ids):
    changed = [x for x in rows if x['certainty_winner']!=x['winner']]
    if any(len(x['co_leaders'])<2 or x['certainty_winner'] not in x['co_leaders'] for x in changed):
        raise ValueError('Certainty altered an untied plurality or selected outside co-leaders')
    observed = sum(x['co_leaders_with_score']>0 for x in rows if len(x['co_leaders'])>1)
    return {'co_leading_questions':sum(len(x['co_leaders'])>1 for x in rows),
            'eligible_ties_with_observed_score':observed,
            'certainty_observable_questions':sum(x['groups_with_score']>0 for x in rows),
            'no_score_chronology_fallbacks':sum(x['certainty_fallback'] for x in rows),
            'winner_changes':len(changed),'unique_plurality_changes':0,
            'certainty_accuracy_pct':100*sum(x['certainty_correct'] for x in rows)/len(rows),
            'delta':paired_flags([x['certainty_correct'] for x in rows],[x['correct'] for x in rows],ids)}


def head_matches(left,right):
    fields = ('seed','token_ids','answer')
    d = {k:sum(a[k]!=b[k] for a,b in zip(left['head_coordinates'],right['head_coordinates'])) for k in fields}
    return {'slots':4,'seed_mismatch':d['seed'],'token_mismatch':d['token_ids'],'answer_mismatch':d['answer']}


def request_seed(q, slot, base):
    dataset_coordinate = q+64 if q<120 else q-120
    return base + dataset_coordinate + 4096*slot


def legal_positions(parent, tokenizer):
    tokens = parent['token_ids']
    ids,probs = parent['raw_top_token_ids'],parent['raw_top_logprobs_fp32']
    if len(ids)!=len(tokens) or len(probs)!=len(tokens):
        raise ValueError('Parent eligibility needs complete token-aligned raw Top4 IDs and probability tapes')
    boundary = parent['pre_boxed_step']
    if boundary is None:
        boundary = len(tokens)
    if not 0 <= boundary <= len(tokens):
        raise ValueError('Parent answer boundary cannot exceed its generated trajectory')
    vocabulary = tokenizer['vocab_size']
    excluded = set(tokenizer['special_token_ids'])
    legal = {}
    for point in range(16,min(256,boundary//2)):
        if len(ids[point])!=4 or len(probs[point])!=4:
            raise ValueError('Unexpected vocabulary tape width in the frozen eligible region')
        alternatives = [(token,prob) for token,prob in zip(ids[point],probs[point])
                        if 0 <= token < vocabulary and token!=tokens[point] and token not in excluded and prob>=log(.05)]
        if alternatives:
            legal[point] = alternatives
    return legal


def replay_parent(q, parent, arm, tokenizer, random_seed):
    legal = legal_positions(parent,tokenizer)
    schedule = list(legal)
    if arm==ENTROPY:
        schedule.sort(key=lambda pos:(-parent['entropy_trace_fp32'][pos],pos))
    elif arm==RANDOM:
        seed = request_seed(q,parent['slot'],random_seed)
        random.Random(seed).shuffle(schedule)
    else:
        raise ValueError('Exact branch replay only compares frozen positional interventions')
    choices = [(pos,token,prob) for pos in schedule for token,prob in legal[pos]][:3]
    identity = [[point,sorted(token for token,_ in options)] for point,options in legal.items()]
    return {'eligible_positions':len(legal),'eligible_alternatives':sum(map(len,legal.values())),
            'eligibility_sha256':sha256(json.dumps(identity,separators=(',',':')).encode()).hexdigest(),
            'coordinates':choices + [None]*(3-len(choices))}


def audit_fork_actions(q, head, tail, arm, tokenizer, protocol):
    result = {}
    if not tail or arm not in (ENTROPY,RANDOM):
        return result
    for parent in head:
        owner = parent['slot']
        planned = replay_parent(q,parent,arm,tokenizer,protocol['random_position_seed'])
        for child,expected in zip(tail[3*owner:3*owner+3],planned['coordinates']):
            if expected is None:
                if child['fork_at'] is not None or child.get('forced_raw_logprob') is not None:
                    raise ValueError('Archived fallback differs from the reconstructed legal-option shortfall')
                if child['prompt_token_ids']!=parent['prompt_token_ids']:
                    raise ValueError('Fresh fallback was not a true base-prompt resample')
                continue
            point,token,prob = expected
            if (child['fork_at']!=point or child['parent_slot']!=owner or child['inherited_token_ids'][-1]!=token
                    or not isclose(child['forced_raw_logprob'],prob,abs_tol=1e-6)
                    or child['eligible_positions']!=planned['eligible_positions']
                    or child['eligible_alternatives']!=planned['eligible_alternatives']):
                raise ValueError(f'Archived fork differs from reconstructed position and alternative at q{q}/slot{child["slot"]}')
        result[str(owner)] = {k:v for k,v in planned.items() if k!='coordinates'}
    return result


def manipulation_check(entropy_rows, random_rows, labels):
    output = {}
    for key, convert in (('parent_position_entropy',float),('fork_at',float),('forced_raw_logprob',exp)):
        joined = []
        for qid,a,b in zip(labels,entropy_rows,random_rows):
            left, right = (row['route']['forks'] for row in (a,b))
            if not left:
                continue
            x, y = ([convert(t[key]) for t in bank if t[key] is not None] for bank in (left,right))
            if len(x)!=len(left) or len(y)!=len(right) or len(x)!=len(y):
                raise ValueError('Missing matched action telemetry in a genuinely forked question')
            joined.append({'source_row_id':qid,'matched_forks':len(x),'entropy_arm_mean':fsum(x)/len(x),
                           'random_arm_mean':fsum(y)/len(y)})
        differences = [r['entropy_arm_mean']-r['random_arm_mean'] for r in joined]
        name = 'forced_raw_probability' if key=='forced_raw_logprob' else key
        output[name] = {'question_count':len(joined),'entropy_arm_median_question_mean':median(
            r['entropy_arm_mean'] for r in joined) if joined else None,'random_arm_median_question_mean':median(
            r['random_arm_mean'] for r in joined) if joined else None,
            'paired_mean_entropy_minus_random':fsum(differences)/len(differences) if joined else None,
            'paired_question_bootstrap_95':bootstrap(differences) if len(differences)>1 else None,'questions':joined}
    return output


def probe_panel(arms, ids, indexes, *, pooled):
    labels = [ids[q] for q in indexes]
    rows = {name:[arms[name]['questions'][q] for q in indexes] for name in ARMS}
    metrics = ('correct','covered','strict_correct','strict_covered','novel_candidate','novel_winner')
    results = {}
    for name, group in rows.items():
        info = tally(group)
        info['certainty_tie_replay'] = within_ties(group,labels)
        info['pooled_gpu_cost'] = arms[name]['cost'] if pooled else None
        info['route'] = {'gate_4of4':sum(q['route']['agreement_gate'] for q in group),
                         'retired':sum(q['route']['retired'] for q in group),
                         'active':sum(bool(q['route']['executed_suffix_slots']) for q in group),
                         'active_with_no_initial_correct_candidate':sum(not q['first_covered']
                             and bool(q['route']['executed_suffix_slots']) for q in group),
                         'retired_with_no_initial_correct_candidate':sum(not q['first_covered']
                             and q['route']['retired'] for q in group),
                         'continuations':sum(q['route']['executed_suffix_slots'] for q in group),
                         'real_forks':sum(q['route']['real_forks'] for q in group),
                         'fallback_resamples':sum(q['route']['fallback_resamples'] for q in group),
                         'unique_physical_fork_prompts_within_question':sum(q['route']['unique_physical_fork_prompts']
                             for q in group),
                         'duplicate_physical_fork_requests_within_question':sum(q['route']['duplicated_fork_request_count']
                             for q in group),
                         'questions_with_duplicate_physical_fork_prompts':sum(bool(q['route']['duplicate_prompt_groups'])
                             for q in group),
                         'real_fork_count_per_active_question_histogram':dict(Counter(str(q['route']['real_forks'])
                             for q in group if q['route']['executed_suffix_slots']))}
        if name!=NATIVE:
            short = [arms[name]['short'][q] for q in indexes]
            short_balanced = [arms[name]['short_balanced'][q] for q in indexes]
            info['same_bank_4plus8_vs_full_4plus12'] = {'4plus8':tally(short),
                  '4plus12_minus_4plus8':compare(group,short,labels,metrics=metrics),
                  '4plus8_parent_balanced':tally(short_balanced),
                  '4plus12_minus_4plus8_parent_balanced':compare(group,short_balanced,labels,metrics=metrics),
                  'prefix_online_gpu_cost':None, 'scope':'Reuse of the same archived K16 gated bank. '
                      'The balanced cut retains both first child slots from each parent block, with the same '
                      'slot numbers for the Base resample comparator.'}
        else:
            info['genuine_novel_winners'] = None
            info['genuine_novel_winner_ids'] = None
            info['novel_candidates'] = None
            info['novel_candidate_ids'] = None
            info['first_uncovered'] = None
            info['own_first4_prefix'] = {'novel_candidates':sum(x['native_own_prefix_novel_candidate'] for x in group),
                'genuine_novel_winners':sum(x['native_own_prefix_novel_winner'] for x in group),
                'scope':'Own K12 first four slots; scheduling and token identities can differ from gated Base4.'}
        results[name] = info
    compare_metrics = metrics[:4]
    comparisons = {f'{left}_vs_{right}':compare(rows[left],rows[right],labels,
                        metrics=compare_metrics if NATIVE in (left,right) else metrics)
                   for left,right in ((ENTROPY,RANDOM),(ENTROPY,BASE),(RANDOM,BASE),(BASE,NATIVE),(ENTROPY,NATIVE),(RANDOM,NATIVE))}
    primary = {}
    subsets = {'both_escalate': [i for i,(a,b) in enumerate(zip(rows[ENTROPY],rows[RANDOM]))
                                if a['route']['executed_suffix_slots'] and b['route']['executed_suffix_slots']],
               'both_fork_at_least_once': [i for i,(a,b) in enumerate(zip(rows[ENTROPY],rows[RANDOM]))
                                          if min(a['route']['real_forks'],b['route']['real_forks'])>0],
               'same_positive_fork_count_per_parent': [i for i,(a,b) in enumerate(zip(rows[ENTROPY],rows[RANDOM]))
                   if a['route']['real_forks']>0 and a['route']['forks_by_parent']==b['route']['forks_by_parent']],
               'both_real_forks_no_fallback': [i for i,(a,b) in enumerate(zip(rows[ENTROPY],rows[RANDOM]))
                    if a['route']['real_forks']==b['route']['real_forks']==12],
               'both_initial_uncovered': [i for i,(a,b) in enumerate(zip(rows[ENTROPY],rows[RANDOM]))
                                         if not a['first_covered'] and not b['first_covered']]}
    for group, subset in subsets.items():
        primary[group] = compare([rows[ENTROPY][i] for i in subset],[rows[RANDOM][i] for i in subset],
                                 [labels[i] for i in subset],metrics=metrics)
    balance = [{'source_row_id':qid,'entropy':a['route']['forks_by_parent'], 'random':b['route']['forks_by_parent'],
                'same_count':a['route']['real_forks']==b['route']['real_forks'],
                'same_per_parent':a['route']['forks_by_parent']==b['route']['forks_by_parent'],
                'same_gate':a['route']['retired']==b['route']['retired'],
                'same_real_and_fallback_slots':a['route']['real_fork_slots']==b['route']['real_fork_slots']
                                              and a['route']['fallback_slots']==b['route']['fallback_slots'],
                'same_parent_eligible_options':a['route']['reconstructed_legal_option_sets']
                                                ==b['route']['reconstructed_legal_option_sets'],
                'shared_initial_prefix':head_matches(a,b),
                'common_parent_coordinates': [list(point) for point in sorted(
                    {(t['parent_slot'],t['fork_at'],t['forced_token']) for t in a['route']['forks']}
                    & {(t['parent_slot'],t['fork_at'],t['forced_token']) for t in b['route']['forks']})]}
               for qid,a,b in zip(labels,rows[ENTROPY],rows[RANDOM])]
    if any(not x['same_real_and_fallback_slots'] or not x['same_parent_eligible_options'] or
           x['shared_initial_prefix']['token_mismatch'] or x['shared_initial_prefix']['seed_mismatch']
           or x['shared_initial_prefix']['answer_mismatch'] for x in balance):
        raise ValueError('Entropy and random failed exact matching of head, parent eligibility or live continuation slots')
    if any(any(value for key,value in head_matches(a,b).items() if key!='slots')
           for a,b in zip(rows[ENTROPY],rows[BASE])):
        raise ValueError('All gated methods must use the exact same initial bank')
    retired = [i for i,row in enumerate(rows[BASE]) if row['route']['retired']]
    active = [i for i,row in enumerate(rows[BASE]) if not row['route']['retired']]
    stop = {'four_of_four_questions':len(retired),
            'comparisons':compare([rows[BASE][i] for i in retired],[rows[NATIVE][i] for i in retired],
                                 [labels[i] for i in retired],metrics=compare_metrics),
            'head_slot_identity_vs_native':[{'source_row_id':labels[i],**head_matches(rows[BASE][i],rows[NATIVE][i])}
                                            for i in retired],
            'scope':'Retired by gated Base4 4/4. Native K12 is an independent serving arm with its own batched first four.'}
    return {'questions':len(labels),'arms':results,'comparisons':comparisons, 'agreement_gate_vs_native':stop,
            'active_gate_vs_native':compare([rows[BASE][i] for i in active],[rows[NATIVE][i] for i in active],
                                            [labels[i] for i in active],metrics=compare_metrics),
            'entropy_vs_random_conditional':primary,'entropy_vs_random_legal_fork_balance':balance,
            'entropy_vs_random_manipulation_check':manipulation_check(rows[ENTROPY],rows[RANDOM],labels)}


def read_prior(prior, ids):
    if not prior.is_dir():
        raise ValueError('Missing Turn35 development-only receipt for historical anchors')
    protocol = read_json(prior/'protocol.json'); summary = read_json(prior/'summary.json')
    if (summary['status']!='COMPLETE' or protocol['dev_sha256']!=PANEL_SHAS['dev'] or protocol['locked_loaded']
            or digest(prior/'protocol.json')!=summary['protocol_sha256']):
        raise ValueError('Expected the unchanged prior 64-dev-only race')
    result, old_gated, old_native = {}, None, None
    for name, stamp in summary['arms'].items():
        path = prior/'arms'/f'{name}.json'
        if digest(path)!=stamp['receipt_sha256']:
            raise ValueError('Prior anchor receipt SHA mismatch')
        data = read_json(path)
        if [r['source_row_id'] for r in data['outcomes']]!=ids:
            raise ValueError('Prior dev coordinate differs from the frozen 64-dev order')
        result[name] = {str(q):{'outcome':data['outcomes'][q], 'retired':not data['second'][q] and name!=NATIVE,
                               'receipt_sha256':stamp['receipt_sha256'],
                               'first4_correct_tickets':sum(t['correct'] for t in data['first'][q][:4]),
                               'last_correct_tickets':sum(t['correct'] for t in (data['first'][q][4:]
                                    if name==NATIVE else data['second'][q])),
                               'head_coordinates':[{k:t[k] for k in ('slot','seed','answer','token_ids')}
                                                   for t in data['first'][q][:4]]} for q in DEV_ANCHORS}
        if name == BASE:
            old_gated = {q: data['outcomes'][q] for q,b in enumerate(data['second']) if not b}
        if name == NATIVE:
            old_native = data['outcomes']
    stop = compare(list(old_gated.values()),[old_native[q] for q in old_gated],[ids[q] for q in old_gated])
    return {'summary_sha256':digest(prior/'summary.json'),'protocol_sha256':summary['protocol_sha256'],
            'arms':result,'agreement_gate_vs_native':stop}


def analyze(run,support_manifest,dev_manifest,prior,tokenizer,original=None):
    support,dev = read_panel(support_manifest,'support'),read_panel(dev_manifest,'dev')
    rows = support + dev
    ids = [row['source_row_id'] for row in rows]
    if len(set(ids))!=len(ids):
        raise ValueError('Support and dev must remain disjoint by source identity')
    protocol,summary = read_json(run/'protocol.json'),read_json(run/'summary.json')
    if (summary['status']!='COMPLETE' or protocol['panel_sha256']!=PANEL_SHAS or protocol['panel_sizes']!=PANEL_SIZES
            or protocol['question_ids']!=ids or protocol.get('locked_loaded') is not False
            or any(protocol.get(k)!=v for k,v in FORK_PROTOCOL.items())
            or set(summary['arms'])!=set(ARMS) or digest(run/'protocol.json')!=summary['protocol_sha256']
            or digest(run/'smoke.json')!=summary['smoke_sha256']):
        raise ValueError('Run identity, arm inventory or original development/support provenance disagrees')
    bank = {name:read_arm(run,summary,name,ids,tokenizer,protocol) for name in ARMS}
    recovery = verify_recovery(original,bank,ids,tokenizer,protocol['recovery']) if protocol.get('recovery') else None
    panels = {'support':probe_panel(bank,ids,list(range(120)),pooled=False),
              'dev':probe_panel(bank,ids,list(range(120,184)),pooled=False),
              'pooled':probe_panel(bank,ids,list(range(184)),pooled=True)}
    historic = read_prior(prior,ids[120:])
    anchors = {}
    for dev_q in DEV_ANCHORS:
        index,qid = audit_anchor(rows,dev_q)
        before = {name:record[str(dev_q)] for name,record in historic['arms'].items()}
        anchors[str(dev_q)] = {'source_row_id':qid,'dev_local_q':dev_q,'global_q':index,
                'turn35_dev_only':{name:{k:v for k,v in row.items() if k!='head_coordinates'}
                                   for name,row in before.items()},
                'turn36_vs_turn35_first_four':{name:head_matches(bank[name]['questions'][index],before[name])
                                              for name in ARMS if name in before},
                'turn36':{name:{k:v for k,v in store['questions'][index].items() if k!='head_coordinates'} | {
                    'same_bank_4plus8':store['short'][index] if name!=NATIVE else None,
                    'same_bank_4plus8_parent_balanced':store['short_balanced'][index] if name!=NATIVE else None}
                    for name,store in bank.items()}}
    def compact(row):
        return {k:v for k,v in row.items() if k!='head_coordinates'}
    return {'status':'COMPLETE','dataset_scope':'MATH L5 support/dev only, 120+64; causal action and fixed-bank replay distinct.',
            'provenance':{'panel_shas':PANEL_SHAS,'run_summary_sha256':digest(run/'summary.json'),
                          'protocol_sha256':summary['protocol_sha256'],'smoke_sha256':summary['smoke_sha256'],
                          'runner_sha256':protocol['runner_sha256'],'analysis_sha256':digest(__file__),
                          'eligibility_tokenizer_sha256':TOKENIZER_SHA,
                          'prior_summary_sha256':historic['summary_sha256'],'prior_protocol_sha256':historic['protocol_sha256'],
                          'arm_receipt_sha256':{name:record['receipt_sha256'] for name,record in bank.items()}},
            'device':summary['device'],'model_load_s':summary['model_load_s'],'warmup_s':summary['warmup_s'],
            'timing_scope':protocol['time_scope'],'panels':panels,'dev_anchors':anchors,
            'recovery':recovery,
            'turn35_dev_only_prior_retired_vs_native':historic['agreement_gate_vs_native'],
            'arm_scores_by_question':{name:[compact(row) for row in store['questions']] for name,store in bank.items()}}


def render(result):
    lines=['# MATH Level 5 · 4+12 probability-fork audit','',
           'Pooled GPU-hour is measured on the actual 184-question batch. Partition rows share that batch. '
           'Shorter-depth and certainty-tie results are fixed-bank replays. Native cache counters are recorded '
           'as engine telemetry. Scheduler reuse and recompute can make them exceed logical prompt-token counts.','']
    if result['recovery']:
        recovery=result['recovery']
        old=recovery['original_contiguous_resample_cost']
        parity=recovery['contract']['failed_first_wave_parity']
        lines += [f"The original comparison aborted before generating random suffixes after {parity['tokens']} "
                  f"of {parity['total']} seeded token streams and {parity['answers']} normalized answers disagreed. "
                  f"The original contiguous resample completed at {old['gpu_h']:.5f} GPU-h. The recovered comparison "
                  f"uses its exact complete canonical Base4, and the native K12 reference is copied byte-for-byte.", '',
                  'Recovered gated costs add one original measured head to each independently timed, cold-prefix '
                  'suffix arm. Only the original resample and native K12 have contiguous end-to-end cost.', '']
    for label, panel in result['panels'].items():
        lines += [f'## {label} · n={panel["questions"]}','',
                  '| Arm | Accuracy | Coverage | First-wave zero hits | Novel candidate / genuinely novel winner | Forks / fallback | GPU-h |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for name,a in panel['arms'].items():
            cost=f"{a['pooled_gpu_cost']['gpu_h']:.5f}" if a['pooled_gpu_cost'] else '—'
            route=a['route']; novel=f"{a['novel_candidates']} / {a['genuine_novel_winners']}" if name!=NATIVE else '—'
            initial=str(a['first_uncovered']) if name!=NATIVE else '—'
            lines.append(f"| `{name}` | {a['accuracy_pct']:.2f}% | {a['coverage_pct']:.2f}% | {initial} | {novel} | "
                         f"{route['real_forks']} / {route['fallback_resamples']} | {cost} |")
        m=panel['comparisons'][f'{ENTROPY}_vs_{RANDOM}']['winner_correctness']
        lo,hi=m['paired_bootstrap_95_pp']; s=panel['agreement_gate_vs_native']['comparisons']
        stop_flags = s['winner_correctness']
        left = s['both_correct'] + stop_flags['rescued']
        right = s['both_correct'] + stop_flags['lost']
        lines += ['',f"Entropy vs random {m['accuracy_delta_pp']:+.2f} pp [{lo:+.2f}, {hi:+.2f}], "
                  f"{m['rescued']} gains and {m['lost']} losses.",
                  f"On {s['questions']} gated 4/4 cases, gated Base4 and native K12 get {left} and {right} correct. "
                  f"Per-question correctness matches on {s['correctness_exact_match_questions']} cases and normalized "
                  f"answers match on {s['answer_exact_match_questions']} cases.",'']
        positions=panel['entropy_vs_random_manipulation_check']['parent_position_entropy']
        if positions['question_count']:
            lines += [f"At matched real forks, the entropy arm shifts mean parent-token entropy by "
                      f"{positions['paired_mean_entropy_minus_random']:+.3f} nats on {positions['question_count']} questions.",'']
        for name,a in panel['arms'].items():
            tie=a['certainty_tie_replay']
            if name!=NATIVE:
                short=a['same_bank_4plus8_vs_full_4plus12']['4plus12_minus_4plus8']['winner_correctness']
                lines.append(f"- `{name}` 4+12 vs same-bank 4+8 {short['rescued']} gains and {short['lost']} losses. "
                             f"Certainty changed {tie['winner_changes']} original co-leader answers.")
                if name in (ENTROPY,RANDOM):
                    r=a['route']
                    lines.append(f"  Unique fork prompts within questions {r['unique_physical_fork_prompts_within_question']} "
                                 f"of {r['real_forks']} executed forks. Across-parent duplicates use distinct seeds.")
            else:
                availability = ('has no matched pre-box telemetry' if not tie['certainty_observable_questions']
                                else f"changes {tie['winner_changes']} co-leader answers")
                lines.append(f"- Native K12 certainty replay {availability}.")
        lines.append('')
    lines += ['## Development anchors','']
    for q,a in result['dev_anchors'].items():
        rows=a['turn36']
        lines.extend([f"Dev q{q} is `{a['source_row_id']}` (global q{a['global_q']}).", '',
                      '| Run | Correct first four | Correct suffix prefix8 / balanced8 / full | Plurality correct prefix8 / balanced8 / full |',
                      '|---|---:|---:|---:|'])
        for name,row in rows.items():
            if name==NATIVE:
                first = row['native_own_first4_correct_tickets']
                counts = f"— / — / {row['native_own_last8_correct_tickets']}"
                result_flags = f"— / — / {int(row['correct'])}"
            else:
                first = row['first_correct_tickets']
                ordered = (row['same_bank_4plus8'],row['same_bank_4plus8_parent_balanced'],row)
                counts = ' / '.join(str(x['second_correct_tickets']) for x in ordered)
                result_flags = ' / '.join(str(int(x['correct'])) for x in ordered)
            lines.append(f"| `{name}` | {first} | {counts} | {result_flags} |")
        if result['recovery']:
            original = result['recovery']['original_contiguous_resample_dev_local_anchors'][q]
            ordered = [original[d] for d in ('prefix_4plus8','balanced_4plus8','full_4plus12')]
            counts = ' / '.join(str(x['second_correct_tickets']) for x in ordered)
            flags = ' / '.join(str(int(x['correct'])) for x in ordered)
            lines.append(f"| Original contiguous resample | {ordered[0]['first_correct_tickets']} | {counts} | {flags} |")
        lines.append('')
    lines += ['', 'Certainty ranks only equally frequent answers by their best finite pre-box score. Chronology breaks '
              'remaining ties. Agreement is an empirical routing rule and cannot guarantee truth or equality with an '
              'independently scheduled K12 bank. A genuinely novel winner has no correct candidate in shared Base4.' ]
    return '\n'.join(lines)+'\n'


def stable_write(path, value, *, markdown=False):
    if path.exists():
        old=path.read_text() if markdown else read_json(path)
        if old!=value:
            raise ValueError(f'Immutable offline audit disagrees with {path}')
        return
    if markdown:
        tmp=path.with_suffix('.tmp')
        tmp.write_text(value)
        tmp.replace(path)
    else:
        atomic_json(path,value)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=RUNS/'math_l5_probability_fork_turn36_bks/race')
    parser.add_argument('--prior',type=Path,default=RUNS/'math_l5_gated_fork_turn35_bks/race')
    parser.add_argument('--original',type=Path,default=RUNS/'math_l5_probability_fork_turn36_bks/race')
    parser.add_argument('--support',type=Path,default=HERE/'math_l5_support120.json')
    parser.add_argument('--dev',type=Path,default=HERE/'math_l5_dev64.json')
    parser.add_argument('--out',type=Path,default=HERE/'gpu_runs/method_sprint/turn36_fork_audit')
    parser.add_argument('--tokenizer-sidecar',type=Path,
                        default=HERE/'gpu_runs/method_sprint/turn36_fork_audit/tokenizer_eligibility.json')
    args=parser.parse_args()
    if args.run.resolve()==args.out.resolve() or 'locked_turn29' in args.out.resolve().parts:
        raise ValueError('Turn36 analysis must have an isolated output directory')
    if digest(args.tokenizer_sidecar)!=TOKENIZER_SHA:
        raise ValueError('The independently pinned BKS tokenizer eligibility receipt changed')
    report=analyze(args.run,args.support,args.dev,args.prior,read_json(args.tokenizer_sidecar),args.original)
    stable_write(args.out/'summary.json',report)
    stable_write(args.out/'summary.md',render(report),markdown=True)


if __name__=='__main__':
    main()
