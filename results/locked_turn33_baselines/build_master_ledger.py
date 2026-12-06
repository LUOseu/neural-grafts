#!/usr/bin/env python3
"""Seal verified locked-cohort aggregates and linked cross-task controls."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))

from blackbox_factorial import paired
from formal_discovery import atomic_json

BKS = 'gpu_runs/method_sprint/bks'
A6000 = 'gpu_runs/method_sprint/a6000'
SPRINT = 'gpu_runs/method_sprint'
QWEN = f'{BKS}/math_l5_locked_turn29_track1'
LLAMA = f'{BKS}/math_l5_locked_turn31_llama_replication'
TRACK2 = f'{BKS}/math_l5_locked_turn29_track2'
RESIDUAL = f'{BKS}/math_l5_locked_turn29_track2_residual_split'
CAA = f'{BKS}/math_l5_locked_turn29_caa'
FREEZE = 'locked_turn29/inputs/math_l5_locked_protocol_turn29.json'
MANIFEST = 'locked_turn29/inputs/math_l5_locked256_turn29.json'
SIZE = 256


class Evidence:
    def __init__(self,root):
        self.root = root
        self.hashes = {}

    def verify(self,name,expected=None):
        if name not in self.hashes:
            checksum = hashlib.sha256()
            with (self.root/name).open('rb') as source:
                for block in iter(lambda:source.read(1<<20),b''):
                    checksum.update(block)
            self.hashes[name] = checksum.hexdigest()
        if expected is not None and self.hashes[name]!=expected:
            raise ValueError(f'Source SHA-256 mismatch: {name}')
        return self.hashes[name]

    def load(self,name,expected=None):
        self.verify(name,expected)
        return json.loads((self.root/name).read_text())

    def receipts(self,folder,hashes):
        for name,expected in hashes.items():
            self.verify(f'{folder}/{name}',expected)


def checked_readout(accuracy,coverage,win_flags,cover_flags):
    if len(win_flags)!=SIZE or len(cover_flags)!=SIZE or any(w and not c for w,c in zip(win_flags,cover_flags)):
        raise ValueError('Invalid paired locked winner or coverage flags')
    if not math.isclose(accuracy,100*sum(win_flags)/SIZE,abs_tol=1e-10) or not math.isclose(
            coverage,100*sum(cover_flags)/SIZE,abs_tol=1e-10):
        raise ValueError('Aggregate disagrees with checked per-question flags')
    return {'correct':sum(win_flags),'covered':sum(cover_flags),'accuracy_pct':accuracy,'coverage_pct':coverage,
            'aggregation_loss_pp':coverage-accuracy}


def actual_pair(left,right,archive=None):
    if len(left)!=SIZE or len(right)!=SIZE:
        raise ValueError('Expected exact pairs on 256 ordered questions')
    observed = paired(left,right)
    if archive is not None and any(not math.isclose(observed[k],archive[k],abs_tol=1e-9) for k in
                                   ('accuracy_delta_pp','rescued','lost')):
        raise ValueError('Archived paired contrast changed')
    if archive is not None and 'paired_bootstrap_95_pp' in archive:
        observed['paired_bootstrap_95_pp'] = archive['paired_bootstrap_95_pp']
    discordance = observed['rescued']+observed['lost']
    fold = min(observed['rescued'],observed['lost'])
    observed['two_sided_exact_p'] = (min(1.,2*sum(math.comb(discordance,i) for i in range(fold+1))/2**discordance)
                                      if discordance else 1.)
    return observed


def model_block(e,family,questions,manifest_sha):
    native_path,readout_path = f'{family}/native/summary.json',f'{family}/readout/summary.json'
    native,readout = e.load(native_path),e.load(readout_path)
    if native['status']!='COMPLETE' or readout['status']!='COMPLETE' or readout['manifest_sha256']!=manifest_sha:
        raise ValueError('Incomplete or wrong model cohort')
    contract = e.load(f'{family}/native/contract.json',native['contract_sha256'])
    e.verify(f'{family}/native/native_prompt_ids.json',native['native_prompt_ids_sha256'])
    engine = e.load(f'{family}/native/engine.json',native.get('engine_sha256'))
    e.verify(native_path,readout['native_summary_sha256'])
    e.verify(f'{family}/native/arms/k20/summary.json',readout['native_k20_summary_sha256'])
    e.receipts(f'{family}/readout/receipts',readout['confidence_receipt_sha256'])
    calibration = (f'{family}/support_calibration.json' if family==LLAMA else
                   'locked_turn29/track1/certainty_support_calibration.json')
    support = e.load(calibration,readout['calibration_sha256'])
    rows, flags = {}, {}
    for k,arm in native['arms'].items():
        folder = f'{family}/native/arms/k{k}'
        arm_path = f'{folder}/summary.json'
        if e.load(arm_path,native['arm_summary_sha256'][k])!=arm:
            raise ValueError('Native arm differs from top-level summary')
        e.receipts(f'{folder}/receipts',arm['receipt_sha256'])
        win = e.load(f'{folder}/winners.json',arm['winners_sha256'])
        if win['question_ids']!=questions or [r['q'] for r in win['winners']]!=list(range(SIZE)):
            raise ValueError('Native arm question positional identities changed')
        rows[k] = {'source':arm_path,'generated_tokens':arm['generated_tokens'],'logical_prefill_tokens':arm['logical_prefill_tokens'],
                   'resident_gpu_h':arm['measured_gpu_resident_h'],'generation_gpu_h':arm['generation_only_gpu_h'],
                   'native_request_p50_p95_s':arm['native_request_p50_p95_s'],'calls':arm['calls']}
        flags[k] = {}
        for mode,stem in (('normalized',''),('strict','strict_')):
            win_flags = [r[stem+'correct'] for r in win['winners']]
            cover_flags = [r[stem+'covered'] for r in win['winners']]
            rows[k][mode] = checked_readout(arm[stem+'score_pct'],arm[stem+'coverage_pct'],win_flags,cover_flags)
            flags[k][mode] = win_flags
    for k,row in rows.items():
        row['versus_independent_native_k20'] = {mode:actual_pair(flags[k][mode],flags['20'][mode])
                                                for mode in ('normalized','strict')}
    replay = {}
    for k,arm in readout['readout_curve'].items():
        columns = ('score_pct','coverage_pct','aggregation_loss_pp','exact_flips','mean_certified_calls','bank_tokens','replay_tokens')
        uniform,certainty = (arm[key] for key in ('normalized_uniform','normalized_certainty'))
        pair = actual_pair(certainty['winner_correct'],uniform['winner_correct'],arm['paired_certainty_vs_uniform'])
        replay[k] = {'uniform':{x:uniform[x] for x in columns},'certainty':{x:certainty[x] for x in columns},
                     'certainty_vs_same_bank_uniform':pair,'measured_online_gpu_h':arm['measured_online_gpu_h']}
        if arm['measured_online_gpu_h'] is not None or uniform['exact_flips'] or certainty['exact_flips']:
            raise ValueError('Certificate results must be exact offline replay')
    return {'native_source':native_path,'readout_source':readout_path,'cost_scope':'independent resident vLLM, warm online arms',
            'native':rows,'setup':e.load(f'{family}/native/setup_cost.json'),'runtime':contract,'engine':engine,
            'readout':replay,'readout_cost':readout['reader_cost'],'readout_support_calibration':support,
            'native_smaller_k_vs_k20_prefix':readout['cross_batch_native_vs_k20_prefix'],
            'readout_pre_boxed_missing':readout['pre_boxed_missing']}


def cisc_block(e,questions):
    path = f'{QWEN}/cisc/summary.json'
    record = e.load(path)
    e.verify(f'{QWEN}/native/summary.json',record['native_summary_sha256'])
    e.verify(f'{QWEN}/native/arms/k20/summary.json',record['native_k20_summary_sha256'])
    e.receipts(f'{QWEN}/cisc/receipts',record['receipt_sha256'])
    if [r['source_row_id'] for r in record['results']]!=questions or record['status']!='COMPLETE':
        raise ValueError('CISC cohort differs')
    results = {}
    for mode in ('native','normalized'):
        un,w = ([r[mode][key] for r in record['results']] for key in ('uniform_correct','cisc_correct'))
        expected = record['totals'][mode]
        if expected['uniform_correct']!=sum(un) or expected['cisc_correct']!=sum(w):
            raise ValueError('CISC result count check failed')
        results[mode] = expected|{'paired':actual_pair(w,un,record['paired_cisc_vs_author_majority'][mode])}
    return {'source':path,'cost':record['cost'],'raw_policy':'Author likelihood CISC and its own comparison plurality',
            'confidence_missing':record['confidence_missing'],'results':results,
            'auc_paired':e.load('locked_turn29/turn32_cisc_paired_auc.json')}


def stage(e,folder,questions,manifest_sha):
    name = f'{folder}/summary.json'
    d = e.load(name)
    if d['source_row_ids']!=questions or d['manifest_sha256']!=manifest_sha or d['status']!='COMPLETE':
        raise ValueError(f'Incomplete or wrong Track2 cohort: {name}')
    e.verify(f'{folder}/contract.json',d['contract_sha256'])
    e.receipts(f'{folder}/receipts',d['receipt_sha256'])
    return d,e.verify(name)


def track2_block(e,questions,manifest_sha):
    shared,shared_sha = stage(e,f'{TRACK2}/shared',questions,manifest_sha)
    handoff = e.load(f'{TRACK2}/split_handoff.json')
    residual_summary = e.load(f'{RESIDUAL}/summary.json')
    if handoff['shared_summary_sha256']!=shared_sha or residual_summary['provenance']['source']['summary_sha256']!=shared_sha:
        raise ValueError('Residual and LoRA split do not reuse the same immutable GPU2 first wave')
    groups = {}
    for home,gpu,names in ((TRACK2,2,list(handoff['summary_sha256_by_arm'])),
                           (RESIDUAL,0,list(residual_summary['arms']))):
        _,base_sha = stage(e,f'{home}/suffix/base',questions,manifest_sha)
        rows = {}
        for name in names:
            source = f'{home}/contrasts/{name}.json'
            raw,digest_arm = stage(e,f'{home}/suffix/{name}',questions,manifest_sha)
            d = e.load(source)
            expected = (handoff['summary_sha256_by_arm'][name] if gpu==2 else
                        residual_summary['arms'][name]['summary_sha256'])
            if digest_arm!=expected or d['source_summary_sha256']!={'shared':shared_sha,'base':base_sha,'treated':digest_arm}:
                raise ValueError('Frozen receipt and paired contrasts disagree')
            if gpu==0:
                e.verify(source,residual_summary['arms'][name]['paired_sha256'])
            row = {'source':source,'arm_receipt':f'{home}/suffix/{name}/summary.json',
                   'suffix_gpu_h':raw['generation_wall_s']/3600,'suffix_generated_tokens':raw['generated_tokens'],
                   'post_grade_s':raw['grading_wall_s'],'calls':raw['offers'],'pooled_cap_abstentions':raw['pool_abstentions'],
                   'same_gpu_first_plus_suffix_gpu_h':(raw['generation_wall_s']+shared['generation_wall_s'])/3600 if gpu==2 else None}
            for mode,key in (('normalized','normalized_uniform'),('strict','official_uniform')):
                v,b = d['treated'][key],d['base'][key]
                row[mode] = checked_readout(v['accuracy_pct'],v['coverage_pct'],v['winner_correct'],v['coverage'])|{
                    'vs_same_card_base':actual_pair(v['winner_correct'],b['winner_correct'],d['comparison'][key]),
                    'coverage_vs_same_card_base':actual_pair(v['coverage'],b['coverage']),
                    'new_after_shared':len(v['newly_covered_after_shared_ids']),
                    'new_coverage_vs_base':len(d['comparison'][key]['rescued_coverage_ids']),
                    'lost_coverage_vs_base':len(d['comparison'][key]['lost_coverage_ids'])}
            rows[name] = row
        groups[f'gpu{gpu}'] = rows
    fixed = e.load(f'{TRACK2}/fixed_prefix.json')
    if fixed['identity']['shared_summary_sha256']!=shared_sha or fixed['prefix_bank']['questions']!=SIZE:
        raise ValueError('Fixed-prefix audit did not use full signed bank')
    fields = ('base_to_arm_kl','base_to_arm_paired_95','argmax_flips','teacher_to_arm_kl',
              'teacher_flips_recovered','teacher_argmax_flips','teacher_flip_recovery','kl_tail','kl_quantiles')
    mechanism = {t:{arm:{k:raw[k] for k in fields if k in raw} for arm,raw in arms.items()}
                 for t,arms in fixed['metrics'].items()}
    return {'shared_source':f'{TRACK2}/shared/summary.json','shared_generation_gpu_h':shared['generation_wall_s']/3600,
            'shared_generated_tokens':shared['generated_tokens'],'gpu2_suffix_online_scope':'GPU2 shared + respective suffix generation calls',
            'gpu0_suffix_online_scope':'GPU0 suffix only; borrowed GPU2 shared first wave enters quality only',
            'groups':groups,'fixed_prefix':{'source':f'{TRACK2}/fixed_prefix.json','bank':fixed['prefix_bank'],
                'restoration':fixed['restoration'],'wall_s':fixed['diagnostic_wall_s'],'metrics':mechanism},
            'crosscard_base_suffix_audit':e.load('locked_turn29/track2_base_suffix_crosscard_audit.json'),
            'engines':{'gpu2':e.load(f'{TRACK2}/contract.json'), 'gpu0':e.load(f'{RESIDUAL}/worker_contract.json')}}


def caa_block(e,questions,freeze_sha):
    source = f'{CAA}/summary.json'
    d = e.load(source)
    contract = e.load(f'{CAA}/contract.json',d['contract_sha256'])
    if d['freeze_sha256']!=freeze_sha or d['status']!='COMPLETE':
        raise ValueError('CAA source freeze differs')
    arms,flags = {},{}
    for name,r in d['results'].items():
        if [a['source_row_id'] for a in r['outcomes']]!=questions:
            raise ValueError('CAA question order changed')
        for q,archive in enumerate(r['outcomes']):
            if e.load(f'{CAA}/receipts/{name}/{q:03}.json')!=archive:
                raise ValueError('CAA native receipt differs from summary')
        fields = ('generated_tokens','prompt_tokens','max_token_truncation_count','latency_p50_s','latency_p95_s',
                  'gpu_hours_serial_requests','offline_grading_seconds','normalized_correct','strict_correct')
        arms[name] = {k:r[k] for k in fields}
        flags[name] = {mode:[a[f'{mode}_correct'] for a in r['outcomes']] for mode in ('normalized','strict')}
        if any(sum(w)!=r[mode+'_correct'] for mode,w in flags[name].items()):
            raise ValueError('CAA normalized/strict scores do not reconcile')
    for name,archive in d['paired'].items():
        left,right = name.split('_vs_')
        for mode,report in archive.items():
            x = mode.removesuffix('_correct')
            pair = actual_pair(flags[left][x],flags[right][x])
            if (pair['rescued']!=report['wins'] or pair['lost']!=report['losses'] or
                    not math.isclose(pair['two_sided_exact_p'],report['two_sided_exact_p'])):
                raise ValueError('CAA paired counts do not reconcile')
    return {'source':source,'arms':arms,'paired':d['paired'],'costs':d['costs'],'engine_contract':contract,
            'absent_arms':'Locked run has Base, positive, negative; seeded random used only on dev.'}


def official_block(e,questions,manifest_sha,freeze_sha):
    result = {}
    flags_path = 'locked_turn29/turn33_official_a6000_paired_flags.json'
    flag_archive = e.load(flags_path,'77644cd403fdb0cf2de073bca130cc2e86f3f91486b83ea6087651412e061127')
    if flag_archive['manifest_sha256']!=manifest_sha:
        raise ValueError('A6000 CPU normalized flags were produced on another cohort')
    e.verify('math_pilot_data.py',flag_archive['grader_source_sha256'])
    for name in ('randopt','logit_psv'):
        directory = f'{A6000}/math_l5_locked_turn29_{name}'
        path = f'{directory}/summary.json'
        d = e.load(path)
        dispatch = e.load(f'{directory}/dispatch_contract.json')
        if (d['status']!='COMPLETE' or d['locked_freeze_sha256']!=freeze_sha or dispatch['dataset_sha256']!=manifest_sha
                or dispatch['implementation_sha256']!=d['bridge_sha256']):
            raise ValueError(f'{name} archived official implementation or lock changed')
        runner = 'official_randopt_dev.py' if name=='randopt' else 'official_logit_psv_dev.py'
        e.verify(runner,d['bridge_sha256'])
        raw = f'{directory}/raw_receipts.jsonl'
        e.verify(raw,d['raw_sha256'])
        rows = [json.loads(line) for line in (e.root/raw).read_text().splitlines()]
        if name=='randopt':
            native_path, = (e.root/directory/'native').glob('*/results.json')
            native = e.load(str(native_path.relative_to(e.root)),d['native_sha256'])
            base = [r['text'] for r in rows if r['phase']=='evaluate_base_model' and r['batch_index']==1]
            groups = defaultdict(list)
            for row in rows:
                if row['phase']=='run_ensemble_evaluation':
                    group = groups[row['batch_index']]
                    if row['q']!=len(group):
                        raise ValueError('RandOpt native test order changed')
                    group.append(row['text'])
            data = [groups[k] for k in sorted(groups)]
            scores = {k:v['accuracy'] for k,v in native['ensemble_results'].items()}
            official_base = 100*native['base_test_accuracy']
            cost = {'elapsed_one_gpu_h':d['allocated_gpu_h_including_setup'],'scope':'A6000 successful attempt, includes native setup/search/evaluation',
                    'stage_wall_s':d['stage_wall_seconds']}
        else:
            native = e.load(f'{directory}/results.json',d['native_result_sha256'])
            sets = {tuple(r['member']) if r['member'] else None:r['texts'] for r in rows}
            base = sets[None]
            data = [sets[r['seed'],r['sigma']] for r in native['selected']]
            scores = {k:100*v for k,v in native['accuracy'].items()}
            official_base = 100*native['base']['test_accuracy']
            cost = {'elapsed_one_gpu_h':d['wall_seconds']/3600,
                    'scope':'A6000 official pipeline wall, includes native setup/search/evaluation'}
        if len(base)!=SIZE or any(len(row)!=SIZE for row in data):
            raise ValueError(f'{name} raw receipts incomplete')
        frozen_flags = flag_archive[name]
        if frozen_flags['raw_sha256']!=d['raw_sha256']:
            raise ValueError(f'{name} paired flags do not link back to the native generate receipts')
        own_base = frozen_flags['base_winner_correct']
        arms = {}
        for k in sorted(scores,key=int):
            wins,coverage = (frozen_flags['arms'][k][f] for f in ('winner_correct','coverage'))
            if sum(wins)!=d['normalized'][k]['wins'] or sum(coverage)!=d['normalized'][k]['coverage']:
                raise ValueError(f'{name} common normalized replay disagrees with official archive')
            arms[k] = {'author_score_pct':scores[k],'normalized':checked_readout(100*sum(wins)/SIZE,100*sum(coverage)/SIZE,wins,coverage),
                       'normalized_vs_own_greedy_base':actual_pair(wins,own_base)}
        result[name] = {'source':path,'dispatch':f'{directory}/dispatch_contract.json','arms':arms,'cost':cost,
            'engine':d.get('runtime_versions',d.get('installed_stack')),
            'author_base_score_pct':official_base,'normalized_own_base_score_pct':100*sum(own_base)/SIZE,
            'native_configs':native.get('config',{'train_samples':native.get('train_samples'),'test_samples':native.get('test_samples')}),
            'author_scores_note':'Each repository retains its original prompt, ranking, decoder and judge; normalized paired comparisons use the same method’s own greedy Base.'}
    manifest = 'locked_turn29/official_runner_sha256sums.txt'
    e.verify(manifest)
    changes = {}
    for line in (e.root/manifest).read_text().splitlines():
        expected,path = line.split()
        current = e.verify(path)
        if current!=expected:
            if path!='queue_math_l5_locked_official_a6000.py':
                raise ValueError(f'Frozen official adapter changed: {path}')
            receipt = f'{A6000}/math_l5_locked_turn29_randopt/retry_dispatcher_sha256.txt'
            e.verify(receipt)
            archive = (e.root/receipt).read_text().split()[0]
            if archive!=current:
                raise ValueError('Retry queue discrepancy is not explained by its archive')
            changes[path] = {'freeze_sha256':expected,'observed_sha256':current,'retry_archive':receipt,
                             'role':'GPU-admission wrapper only; author measurement modules retain the frozen hashes'}
    return result|{'sources_admission_wrapper_exception':changes,'normalized_cpu_replay_source':flags_path,
                   'normalized_cpu_replay_runtime':{key:flag_archive[key] for key in ('python','sympy')}}


def diagnostic_groups(strata,k,reader):
    source = strata['results'][k]['groups']
    out = {}
    for name in ('all_mixed','all_correct','all_wrong','mixed_mv_win','mixed_agg_loss','mixed_agg_loss/correct_wrong_gap_le2'):
        d = source[name]
        stats = d['readers'][reader]
        out[name] = {'n':d['questions'],'auc':{x:stats['auc_observed'][x] for x in
                ('questions','macro_auc','question_bootstrap_95')},'missing_tickets':stats['missing_tickets'],
                'policy_delta':d['policy_deltas'].get(reader)}
    questions = strata['results'][k]['questions']
    changes = [q['policies'][reader] for q in questions if q['policies'][reader]['changed']]
    return {'groups':out,'policy_delta_all':source['all']['policy_deltas'][reader],
            'changed_answers_tied_top':sum(p['ties_broken_within_top'] for p in changes),
            'changed_answers_total':len(changes),'overturned_pluralities':sum(p['overturned_plurality'] for p in changes)}


def mechanism(e):
    source = f'{SPRINT}/stratified_readout_audit.json'
    d = e.load(source)
    result = {'source':source}
    for model,name in (('qwen','math'),('llama','math_llama')):
        record = d[name]
        result[model] = {'provenance':record['provenance'], 'diagnostics':{
            k:diagnostic_groups(record,k,'pre_boxed_self_certainty') for k in ('k4','k20')},
            'odds_evens_k20':record['cross_slots_k20']}
    return result,d


def countdown_block(e,strata):
    source = f'{SPRINT}/locked_countdown_verdict.json'
    d = e.load(source)
    if d['n']!=SIZE or len(d['factorial'])!=19 or not d['complete']:
        raise ValueError('Expected the complete locked 19-cell factorial')
    fac = f'{A6000}/factorial_seed2861_independent'
    e.load(f'{fac}/summary.json')
    e.verify('gpu_runs/formal_seed2861/serving/base_k50_batched.json',d['archive']['receipt_sha256'])
    e.verify('gpu_runs/formal_seed2861/split.json',d['split_sha256'])
    grid = {}
    for name,row in d['factorial'].items():
        e.receipts(f'{fac}/test',row['ticket_sha256'])
        grid[name] = {key:row[key] for key in ('temperature','experts','repeats','accuracy_pct','coverage_pct',
                  'aggregation_loss_pp','error','full_generated_tokens','exact_flips','versus_archived_base_k50','versus_base_1x20')}
    frontier = f'{BKS}/bks_3090_frontier'; fr = e.load(f'{frontier}/summary.json')
    for key in fr['arms']:
        e.verify(f'{frontier}/{key}.json')
    formal = 'gpu_runs/bks_lora_campaign/qwen_countdown_seed2861/serving'
    campaign = e.load(f'{formal}/summary.json')
    for key in campaign['per_arm']:
        e.verify(f'{formal}/{key}.json')
    summary = f'{frontier}/countdown_k50_full_readout.json'
    readout = e.load(summary)
    e.verify(f'{BKS}/contrastive_countdown/spectral_summary.json',e.load(f'{frontier}/countdown_k50_audit.json')['source_sha256'])
    e.verify(f'{SPRINT}/countdown_k50_stratified_scores.json',strata['countdown']['provenance']['score_export_sha256'])
    k50 = {name:{k:row[k] for k in ('accuracy_pct','coverage_pct','aggregation_loss_pp','mean_certificate_calls',
           'mean_calls','zero_flips','versus_matched_uniform','versus_same_run_base50','execution') if k in row}
           for name,row in readout['test_arms']['50'].items()}
    group = strata['countdown']['result']['groups']
    groups = {key:{'questions':group[key]['questions'],'readers':{reader:{
        'auc':{x:values['auc_observed'][x] for x in ('questions','macro_auc','question_bootstrap_95')},
        'top_wrong_gap':values['correct_minus_top_wrong_mean']} for reader,values in group[key]['readers'].items()}}
        for key in ('mixed_mv_win','mixed_agg_loss','mixed_agg_loss/correct_wrong_gap_le2')}
    return {'factorial_source':source,'factorial19':grid,'archived_base_k50':{x:d['archive'][x] for x in
            ('accuracy_pct','coverage_pct','aggregation_loss_pp','temperature','k','allocated_gpu_s')},
            'factorial_confirmatory_routes':d['replication_checks'],'best_verified_recipe':d['best_verified_recipe'],
            'lora_request_frontier_source':f'{frontier}/summary.json','lora_request_frontier':fr,
            'formal_lora_11_source':f'{formal}/summary.json','formal_lora_11':campaign,
            'k50_archived_readout_source':summary,'k50_archived_readout':k50,'k50_strata':groups,
            'k50_readout_test_gpu_h':readout['test_gpu_s']/3600,'k50_cost_scope':readout['execution']}


def gsm_block(e):
    path = f'{SPRINT}/gsm8k_format_audit.json'
    x = e.load(path)
    losses = x['test_loss_questions_under_official_uniform']
    rescues = [r for r in losses if r['official_hidden_rescue']]
    if len(losses)!=11 or len(rescues)!=4 or not all(r['official_uniform_is_numeric_match'] for r in rescues):
        raise ValueError('GSM8K official improvement does not match stated format diagnostic')
    fields = ('accuracy_pct','coverage_pct','loss_pp','exact_flips','paired_against_uniform')
    return {'source':path,'scope':'Offline exact Decimal equivalence with vote re-grouping. Existing extracted answers only.',
            'metrics':{mode:{key:{k:row[k] for k in fields} for key,row in arms.items()} for mode,arms in x['replay'].items()},
            'strict_hidden_rescues':len(rescues),'strict_hidden_rescues_already_numerically_correct':len(rescues),
            'strict_mixed_support':x['analysis']['support'],'auc_test':x['diagnostic_auc']['test']}


def build(root):
    e = Evidence(root)
    freeze = e.load(FREEZE)
    fsha = e.verify(FREEZE)
    panel = e.load(MANIFEST,freeze['locked_manifest_sha256'])['test']
    ids = [q['source_row_id'] for q in panel]
    if len(ids)!=SIZE or len(set(ids))!=SIZE:
        raise ValueError('Master ledger requires the complete frozen 256 panel')
    sha = e.verify(MANIFEST)
    mech,strata = mechanism(e)
    ledger = {'schema':'master_ledger_turn33_v1','study_freeze_sha256':fsha,'math_manifest_sha256':sha,'cohort_size':SIZE,
            'math_qwen':model_block(e,QWEN,ids,sha),'math_llama':model_block(e,LLAMA,ids,sha),
            'math_qwen_cisc':cisc_block(e,ids),'math_stratified_readout':mech,'math_qwen_track2':track2_block(e,ids,sha),
            'math_qwen_official_caa':caa_block(e,ids,fsha),'math_qwen_author_a6000':official_block(e,panel,sha,fsha),
            'cross_task_countdown':countdown_block(e,strata),'cross_task_gsm8k_formatting':gsm_block(e)}
    e.verify('locked_turn29/build_master_ledger.py')
    ledger['source_sha256'] = dict(sorted(e.hashes.items()))
    return ledger


def fmt(value,n=2):
    return '—' if value is None else f'{value:.{n}f}'


def interval(metric,interval_key='paired_bootstrap_95_pp',delta_key='accuracy_delta_pp'):
    lo,hi = metric[interval_key]
    return f'{metric[delta_key]:+.2f} [{lo:+.2f}, {hi:+.2f}]'


def link(path,label='源回执'):
    target = path.removeprefix('locked_turn29/') if path.startswith('locked_turn29/') else f'../{path}'
    return f'[{label}]({target})'


def render(d):
    text = ['# Master Ledger — locked MATH L5 256', '',
        '所有 MATH 主块使用同一组 256 道冻结题。以下在线 GPU-hour 来自各自运行回执。Qwen 与 Llama 的 K20 前缀回放、真机不同 K 批量生成、官方基线原生评分，以及 Countdown/GSM8K 外部参照分别记账。',
        '',f'冻结协议 SHA-256 `{d["study_freeze_sha256"]}`。题集 SHA-256 `{d["math_manifest_sha256"]}`。'
        f' [冻结协议](inputs/math_l5_locked_protocol_turn29.json) · [机器读总账](MASTER_LEDGER_TURN33.json) · [输出校验](MASTER_LEDGER_TURN33.sha256)',
        '', '## 平台与推理后端', '',
        '| 数据块 | 实测平台 | 推理/测量环境 |', '|---|---|---|']
    for name in ('qwen','llama'):
        e = d[f'math_{name}']['engine']
        text.append(f'| {name} 原生 K 曲线 | BKS GPU1 · {e["gpu"]} | vLLM {e["vllm"]} (V1={e["vllm_use_v1"]}) · Torch {e["torch"]} · CUDA {e["cuda"]} |')
    for name,info in d['math_qwen_track2']['engines'].items():
        text.append(f'| Track2 {name} | BKS {name.upper()} · RTX 3090 | Hugging Face BF16 SDPA · Torch {info["torch"]} · '
                    f'Transformers {info["transformers"]} · 官方 PEFT {info["peft_version"]} |')
    caa = d['math_qwen_official_caa']['engine_contract']
    text.append(f'| CAA | BKS GPU3 · RTX 3090 | 官方 CAA 原生 Hugging Face BF16 逐题生成 · author top-k '
                f'{caa["sampler"]["author_top_k"]} |')
    for name in ('randopt','logit_psv'):
        e = d['math_qwen_author_a6000'][name]['engine']
        text.append(f'| {name} | OAB · RTX A6000 | 官方原生 vLLM {e["vllm"]} · Torch {e["torch"]} · Transformers {e["transformers"]} |')
    text.extend(['','MATH 置信度轨迹后读出采用原生 token ID 的 BF16 Hugging Face SDPA 前向。成本留在各自平台和账本口径。',
                 '', '## MATH 原生生成与同票箱读出', ''])
    for name,title in (('qwen','Qwen2.5-7B-Instruct'),('llama','Llama-3.1-8B-Instruct')):
        area = d[f'math_{name}']
        text.extend([f'### {title}', '',
            '| 独立真机 K | 规范化准确率 / 覆盖 % | Strict 准确率 / 覆盖 % | 生成 token | GPU-hour | 规范化 Δ vs 原生 K20 pp [95% CI] |',
            '|---:|---:|---:|---:|---:|---|'])
        for k,r in area['native'].items():
            n,s = r['normalized'],r['strict']
            text.append(f'| {k} | {n["accuracy_pct"]:.2f} / {n["coverage_pct"]:.2f} | {s["accuracy_pct"]:.2f} / {s["coverage_pct"]:.2f} | '
                        f'{r["generated_tokens"]:,} | {r["resident_gpu_h"]:.5f} | {interval(r["versus_independent_native_k20"]["normalized"])} |')
        text.extend(['', f'成本采用连续批量原生生成与同批计时。独立 K 的区间按相同题目配对，票箱由各自独立调度生成。{link(area["native_source"])}', '',
            '| 同 K20 票箱前缀 | 规范化均匀 % | 规范化 certainty % | Δ pp [95% CI] | 救 / 损 | Certainty 平均认证调用 | 翻转 |',
            '|---:|---:|---:|---|---:|---:|---:|'])
        for k,r in area['readout'].items():
            left,right,p = r['uniform'],r['certainty'],r['certainty_vs_same_bank_uniform']
            text.append(f'| {k} | {left["score_pct"]:.2f} | {right["score_pct"]:.2f} | {interval(p)} | {p["rescued"]}/{p["lost"]} | '
                        f'{right["mean_certified_calls"]:.3f} | {right["exact_flips"]} |')
        cost = area['readout_cost']
        text.extend(['', f'K20 生成 {cost["native_k20_gpu_resident_h"]:.5f} GPU-hour，归档轨迹读出增量 '
                     f'{cost["one_card_reader_gpu_h"]:.5f} GPU-hour，另记冷启动秒数 {fmt(cost["model_load_wall_s"])}。认证是离线回放，尚无实测在线节省。{link(area["readout_source"])}',''])
    q = d['math_qwen_cisc']
    text.extend(['### Qwen K20 官方 CISC', '', '| 判分 | 同票箱作者均匀 / CISC | Δ pp [95% CI] | 救 / 损 |', '|---|---:|---|---:|'])
    for mode,r in q['results'].items():
        p = r['paired']
        text.append(f'| {mode} | {r["uniform_correct"]}/256 / {r["cisc_correct"]}/256 | {interval(p)} | {p["rescued"]}/{p["lost"]} |')
    text.extend(['', f'原生二元置信度读取额外消耗 {q["cost"]["one_card_reader_gpu_h"]:.5f} GPU-hour，未重新生成答案。作者判分保留为 native。{link(q["source"])}',''])
    m = d['math_stratified_readout']
    text.extend(['### 读出机制核对', '', '| 模型 | K | 变化中严格并列破平 | 覆写原唯一多数 | 精确配对 p |', '|---|---:|---:|---:|---:|'])
    for name in ('qwen','llama'):
        for k,u in m[name]['diagnostics'].items():
            p = u['policy_delta_all']
            text.append(f'| {name} | {k} | {u["changed_answers_tied_top"]}/{u["changed_answers_total"]} | {u["overturned_pluralities"]} | {p["exact_two_sided_sign_p"]:.4f} |')
    text.extend(['', '| 模型 | K20 mixed-MV-win AUROC [95%] | K20 mixed aggregation-loss AUROC [95%] |', '|---|---|---|'])
    for name in ('qwen','llama'):
        g = m[name]['diagnostics']['k20']['groups']
        metrics = [g[k]['auc'] for k in ('mixed_mv_win','mixed_agg_loss')]
        cols = [f'{u["macro_auc"]:.3f} [{u["question_bootstrap_95"][0]:.3f}, {u["question_bootstrap_95"][1]:.3f}] (n={u["questions"]})' for u in metrics]
        text.append(f'| {name} | {cols[0]} | {cols[1]} |')
    text.extend(['', '| 模型 | 奇偶交错 MV-win AUROC [95%] | 奇偶交错聚合失败 AUROC [95%] |', '|---|---|---|'])
    for name in ('qwen','llama'):
        g = m[name]['odds_evens_k20']['combined']
        stats = [g[key]['pre_boxed_self_certainty'] for key in ('mixed_mv_win','mixed_agg_loss')]
        cols = [f'{u["macro_auc"]:.3f} [{u["question_bootstrap_95"][0]:.3f}, {u["question_bootstrap_95"][1]:.3f}] (n={u["questions"]})' for u in stats]
        text.append(f'| {name} | {cols[0]} | {cols[1]} |')
    text.extend(['', '交错检验用半箱分层、另半箱测量，且两个半箱均须混合。Llama 失败层分数由全票箱 0.515 变为交错 0.613，题集也变化。'
                 ' 因此“失败层恒等随机”超出证据。'
                 f'{link(m["source"],"规范分层审计")}',''])
    for name in ('qwen','llama'):
        b = d[f'math_{name}']
        diff = b['native_smaller_k_vs_k20_prefix']['k4']
        text.append(f'{name} 的独立原生 K4 与 K20 前缀 K4 有 {diff["normalized_answer_mismatch_tickets"]}/{diff["audited_tickets"]} 张规范化票不一致。'
                    f' K20 缺失 pre-boxed 分数 {b["readout_pre_boxed_missing"]}/5120。{link(b["readout_source"])}')
    text.append('')
    t = d['math_qwen_track2']
    text.extend(['## MATH Qwen 深层与输出控制', '',
       '| 真机 | 臂 | 规范化准确 / 覆盖 % | Strict 准确 / 覆盖 % | 规范化 Δ vs 同卡 Base pp [95% CI] | Strict Δ [95% CI] | 覆盖救 / 损 | suffix GPU-hour | 同卡 Base4+suffix GPU-hour |',
       '|---|---|---:|---:|---|---|---:|---:|---:|'])
    for device,arms in t['groups'].items():
        for name,r in arms.items():
            n,s = r['normalized'],r['strict']
            text.append(f'| {device} | [{name}](../{r["source"]}) | {n["accuracy_pct"]:.2f}/{n["coverage_pct"]:.2f} | '
                        f'{s["accuracy_pct"]:.2f}/{s["coverage_pct"]:.2f} | {interval(n["vs_same_card_base"])} | {interval(s["vs_same_card_base"])} | '
                        f'{n["new_coverage_vs_base"]}/{n["lost_coverage_vs_base"]} | {r["suffix_gpu_h"]:.5f} | {fmt(r["same_gpu_first_plus_suffix_gpu_h"],5)} |')
    x = t['crosscard_base_suffix_audit']
    text.extend(['', f'共享 Base4 在 GPU2 实测 {t["shared_generation_gpu_h"]:.5f} GPU-hour。GPU0 借用该票箱提供质量比较，GPU0 的成本仅计同卡 suffix。'
                     f' 双卡 Base suffix 的 {x["matched_batches"]} 批、{x["matched_dispatched_tickets"]} 票及 {x["matched_tokens"]:,} token 逐行一致，'
                     f' GPU0 wall 差 {x["gpu0_minus_gpu2_wall_pct"]:+.3f}%。{link("locked_turn29/track2_base_suffix_crosscard_audit.json","跨卡 Base 核验")}', '',
       '| 固定前缀 T | 臂 | KL(Base‖臂) | KL(教师‖控制器) | argmax 变化 | 复现教师变化 % | 最重 1% KL 质量 | 最重 5% KL 质量 |',
       '|---:|---|---:|---:|---:|---:|---:|---:|'])
    for temp,arms in t['fixed_prefix']['metrics'].items():
        for name,r in arms.items():
            frac = r.get('teacher_flip_recovery')
            text.append(f'| {temp} | {name} | {r["base_to_arm_kl"]:.5f} | {fmt(r["teacher_to_arm_kl"] if frac is not None else None,5)} | '
                        f'{r["argmax_flips"]} | {fmt(100*frac if frac is not None else None,1)} | '
                        f'{100*r["kl_tail"]["largest_1_pct_mass_share"]:.1f}% | {100*r["kl_tail"]["largest_5_pct_mass_share"]:.1f}% |')
    text.extend(['',f'固定前缀覆盖 {t["fixed_prefix"]["bank"]["questions"]} 题、{t["fixed_prefix"]["bank"]["positions"]} 个位置，校验了基座恢复和未合并 PEFT 权重哈希。'
                    f' KL 审计独立于在线计时。{link(t["fixed_prefix"]["source"])}',''])
    c = d['math_qwen_official_caa']
    text.extend(['## MATH Qwen 官方基线', '', '### BKS CAA 同卡原生 top-1', '',
         '| 臂 | 规范化 / Strict 正确数 | 生成 token | serial GPU-hour | P50 / P95 秒 |', '|---|---:|---:|---:|---:|'])
    for name,r in c['arms'].items():
        text.append(f'| {name} | {r["normalized_correct"]}/{r["strict_correct"]} | {r["generated_tokens"]:,} | '
                    f'{r["gpu_hours_serial_requests"]:.5f} | {r["latency_p50_s"]:.2f}/{r["latency_p95_s"]:.2f} |')
    text.extend(['','| 配对 | 规范化 Δ pp [95% CI] | Strict Δ pp [95% CI] | 规范化 精确双侧 p |','|---|---|---|---:|'])
    for name,raw in c['paired'].items():
        a,s = raw['normalized_correct'],raw['strict_correct']
        text.append(f'| {name} | {interval(a,"paired_95_pp","delta_pp")} | {interval(s,"paired_95_pp","delta_pp")} | {a["two_sided_exact_p"]:.4f} |')
    text.extend(['',f'CAA 保留原生单题 top-1，GPU-hour 为聚合单题请求时间。随机干预仅有 dev 对照。{link(c["source"])}','',
        '### A6000 官方 RandOpt 与 Logit PSV','',
        '| 原生实现 | K | 作者准则 % | 公共规范化准确 / 覆盖 % | 规范化 Δ vs 该实现的贪心 Base pp [95% CI] | 完整运行 GPU-hour |',
        '|---|---:|---:|---:|---|---:|'])
    for method in ('randopt','logit_psv'):
        a = d['math_qwen_author_a6000'][method]
        for k,r in a['arms'].items():
            n = r['normalized']
            text.append(f'| [{method}](../{a["source"]}) | {k} | {r["author_score_pct"]:.2f} | {n["accuracy_pct"]:.2f}/{n["coverage_pct"]:.2f} | '
                        f'{interval(r["normalized_vs_own_greedy_base"])} | {a["cost"]["elapsed_one_gpu_h"]:.5f} |')
    text.extend(['','两条 A6000 轨迹遵循各自原生 prompt、搜索、解码及评分。成本是每次运行共用的搜索和生成总墙钟。RandOpt 成功重试调度器的 GPU 准入阈值发生变化，方法代码及已冻结题集 SHA-256 保留在原始签名和成功派发回执。',''])
    game = d['cross_task_countdown']
    text.extend(['## Countdown 独立外部参照', '',
        '| 固定 20 票格 | T | 准确 % | 覆盖 % | 聚合损失 pp | 错误相关 | Δ vs 归档 Base K50 pp [95% CI] |',
        '|---|---:|---:|---:|---:|---:|---|'])
    for name,r in game['factorial19'].items():
        text.append(f'| {name} | {r["temperature"]:.1f} | {r["accuracy_pct"]:.2f} | {r["coverage_pct"]:.2f} | {r["aggregation_loss_pp"]:.2f} | '
                    f'{r["error"]["mean_error_pearson"]:.3f} | {interval(r["versus_archived_base_k50"])} |')
    text.extend(['',f'归档 Base K50 为 {game["archived_base_k50"]["accuracy_pct"]:.2f}%。19 格累计各自使用的票箱结果，各臂独立线上 GPU-hour 未实测。'
                     f' {link(game["factorial_source"])}','',
        '| BKS 官方 LoRARequest 三臂 | 准确率 % | 实测在线 GPU-hour | 生成 token | 峰值设备占用 MiB |', '|---|---:|---:|---:|---:|'])
    for name,r in game['lora_request_frontier']['arms'].items():
        text.append(f'| {name} | {r["accuracy_pct"]:.2f} | {r["allocated_gpu_hours"]:.5f} | {r["generated_tokens"]:,} | '
                    f'{r["peak_memory"]["peak_online_device_memory_mib_sampled"]} |')
    fr = game['lora_request_frontier']['paired']['base_k50_batched']
    text.extend(['', f'同卡 Tandem 相对 Base K50 的 Δ 为 {interval(fr,"paired_question_bootstrap_ci95_pp")} pp。GPU-hour 下降同时准确率下降，正式非劣判断为 {fr["noninferiority_supported"]}。'
                     f' {link(game["lora_request_frontier_source"])}','',
        '| BKS 正式 11 臂 | 准确率 % | 服务 GPU-hour | 翻转 |', '|---|---:|---:|---:|'])
    for name,r in game['formal_lora_11']['per_arm'].items():
        text.append(f'| {name} | {r["accuracy_pct"]:.2f} | {r["allocated_one_gpu_s"]/3600:.5f} | {r["audit_flips"]} |')
    text.extend(['', link(game['formal_lora_11_source'],'独立正式 11 臂、离线发现与回收测算'),'',
       '| Countdown K50 同票箱读出 | 准确率 % | 覆盖 % | 聚合损失 pp | 回放调用 | Δ vs 同票箱均匀 pp [95% CI] |',
       '|---|---:|---:|---:|---:|---|'])
    for name,r in game['k50_archived_readout'].items():
        p = r['versus_matched_uniform']
        text.append(f'| {name} | {r["accuracy_pct"]:.2f} | {r["coverage_pct"]:.2f} | {r["aggregation_loss_pp"]:.2f} | '
                    f'{fmt(r.get("mean_certificate_calls",r.get("mean_calls")),3)} | {interval(p)} |')
    text.extend(['',f'公开验证器优先命中是 Countdown 任务专属读出，占用这份完整归档而回放调用。{link(game["k50_archived_readout_source"])}',''])
    g = d['cross_task_gsm8k_formatting']
    text.extend(['## GSM8K 判分格式诊断','',
       '| 口径 | 票箱读出 | 准确率 % | 覆盖 % | 聚合损失 pp | Δ vs 同口径均匀 pp [95% CI] |',
       '|---|---|---:|---:|---:|---|'])
    for mode,arms in g['metrics'].items():
        for name,r in arms.items():
            p = r['paired_against_uniform']
            text.append(f'| {mode} | {name} | {r["accuracy_pct"]:.2f} | {r["coverage_pct"]:.2f} | {r["loss_pp"]:.2f} | {interval(p)} |')
    text.extend(['',f'官方口径的 4 次 hidden 救题全部是已数值等价的格式差异。规范化重分组后 hidden 相对均匀为 −0.78 pp。{link(g["source"])}','',
        f'机器读账本封存 {len(d["source_sha256"]):,} 个经 SHA-256 核验的源文件。'])
    return '\n'.join(text)+'\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=PROJECT)
    parser.add_argument('--out',type=Path,default=PROJECT/'locked_turn29')
    args = parser.parse_args()
    data = build(args.root)
    markdown = render(data)
    args.out.mkdir(parents=True,exist_ok=True)
    stem = args.out/'MASTER_LEDGER_TURN33'
    js,md = stem.with_suffix('.json'),stem.with_suffix('.md')
    atomic_json(js,data)
    md.write_text(markdown)
    seal = stem.with_suffix('.sha256')
    seal.write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n' for p in (js,md)))
    print(f'Sealed {len(data["source_sha256"])} linked source files: {seal}')


if __name__=='__main__':
    main()
