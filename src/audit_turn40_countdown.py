#!/usr/bin/env python3
"""Rebuild Countdown GRPO training and same-card merged dev64 ledgers from immutable receipts."""

import argparse
from collections import defaultdict
from math import isclose, isfinite, sqrt
from pathlib import Path
from random import Random
from statistics import mean, stdev

from audit_turn38_countdown import OFFICIAL_REWARD_SHA, paired_outcomes
from formal_discovery import atomic_json, digest, read_json
from turn38_countdown import GPU_UUID, MAX_NEW, MODEL_SHA, TOKENIZER_SHA
from turn39_countdown import DEV_SHA
from turn40_countdown_data import HERE, OUTPUT, SOURCE, judges
from turn40_countdown_eval import DECODE_SEED, DEPTH, MODES, ORIGINAL_VOCAB, SLOTS, TARGET_MODULES, ballot_metrics


RUN = HERE / 'gpu_runs/method_sprint/bks/turn40_countdown'
SUPPORT_SHA = 'b6412cadd70b3e704d9e3c1172b1fb1f6a7e3abc67b0c85fdc20d71ad17419c9'
SEED = 40126


def merge_fidelity(manifest):
    targets = list(manifest['targets'].values())
    elements = sum(row['elements'] for row in targets)
    changed = sum(row['changed_elements'] for row in targets)
    ideal = sqrt(sum(row['fp32_delta_rms']**2 * row['elements'] for row in targets)/elements)
    error = sqrt(sum(row['rmse_bf16_rounding']**2 * row['elements'] for row in targets)/elements)
    return {'projection_count':len(targets),'elements':elements,'changed_elements':changed,
            'changed_fraction':changed/elements,'ideal_fp32_delta_rms':ideal,'bf16_rounding_rms':error,
            'rounding_to_delta_rms':error/ideal if ideal else None}


def check_step(row, number, questions, cap, support=None, decode=None):
    rewards, draws, updates = row['rewards'], row['samples'], row['updates']
    if (row['step'] != number or row['questions'] != questions or len(rewards) != len(questions)*8
            or len(draws) != len(rewards) or len(updates) != 1 or updates[0]['inner_update'] != 1):
        raise ValueError('Recorded step changed the frozen question schedule or grouped denominator')
    tokens = sum(len(x['completion']) for x in draws)
    if (tokens != row['completion_tokens'] or row['old_live_values_checked'] != tokens
            or not 0 <= row['old_live_check_ticket_mean_abs_lprobs'] < 1
            or not isfinite(updates[0]['grad_norm']) or not -.000001 <= updates[0]['kl_behavior_nats']
            or not 0 <= updates[0]['clipped_token_fraction'] <= 1):
        raise ValueError('Incomplete current-policy log-prob, KL, clipping or completion audit')
    mixed = 0
    for start in range(0,len(rewards),8):
        scores = rewards[start:start+8]
        avg, std = mean(scores), stdev(scores)
        mixed += len(set(scores)) > 1
        for r, score in zip(draws[start:start+8], scores):
            stop = r['finish_reason']
            if stop not in ('length','stop') or not 0 < len(r['completion']) <= cap or score not in (0.,1.):
                raise ValueError('Invalid sampled ticket length cap or nonbinary official reward')
            if stop == 'length' and score:
                raise ValueError('The frozen cap-zero GRPO rule gave a capped draw credit')
            if not isclose(r['advantage'],(score-avg)/(std+.0001),rel_tol=1e-9,abs_tol=1e-10):
                raise ValueError('Frozen equal-question GRPO group advantage changed')
            if decode is not None and stop == 'stop':
                label = judges()[2].is_answer_correct(decode(r['completion']),support[questions[start//8]])
                if float(label) != score:
                    raise ValueError('Stored on-policy draw failed independent official reward replay')
    if (mixed != row['mixed_group_count'] or not isclose(mean(rewards),row['mean_reward'])
            or row['cap_count'] != sum(r['finish_reason']=='length' for r in draws)):
        raise ValueError('Step summary percentages do not reproduce from sampled tickets')


def training(folder, arm, n, support, decode):
    contract_file = folder / 'contract.json'
    contract, summary = read_json(contract_file), read_json(folder/'summary.json')
    expected = {'rank':16,'alpha':32,'group_size':8,'temperature':.8,'top_p':1.,'top_k':0,
                'kl_beta':.04,'micro_reuse_updates':1,'cap_reward_zero':True,'cap_new_tokens':MAX_NEW,
                'steps':n,'support_per_step':5,'support_count':120,'support_exposure':5*n,
                'support_manifest_sha256':SUPPORT_SHA,'seed':SEED,'lr':.00003,'rollout_backend':'live',
                'model_config_sha256':MODEL_SHA,'task':'countdown','arm':arm}
    layers = list(DEPTH[arm] or range(28))
    if (any(contract[k]!=value for k,value in expected.items()) or contract['layers']!=layers
            or set(contract['target_modules'])!=TARGET_MODULES or contract['trainable_tensors']!=2*len(layers)*7
            or digest(contract_file)!=summary['contract_sha256'] or summary['status']!='COMPLETE'
            or (summary['rollout_steps'],summary['optimizer_updates'],summary['rollouts'])!=(n,n,n*40)
            or any(digest(folder/path)!=sha for path,sha in summary['checkpoint_sha256'].items())):
        raise ValueError('Training summary drifted from the declared official PEFT GRPO contract')
    ids = list(support)
    Random(SEED).shuffle(ids)
    steps = []
    for j in range(n):
        path = folder / f'step_{j+1:03d}.json'
        if digest(path)!=summary['receipt_sha256'][path.name]:
            raise ValueError('An immutable sampled GRPO step receipt changed')
        record = read_json(path)
        check_step(record,j+1,ids[5*j:5*j+5],MAX_NEW,support,decode)
        steps.append(record)
    tokens = sum(row['completion_tokens'] for row in steps)
    if tokens != summary['completion_tokens']:
        raise ValueError('Training completion token ledger drifted')
    return {'contract':contract,'summary':summary,'steps':n,'rollouts':n*40,'completion_tokens':tokens,
            'rewarded_tickets':sum(sum(x['rewards']) for x in steps),
            'mixed_groups':sum(x['mixed_group_count'] for x in steps),'cap_hits':sum(x['cap_count'] for x in steps),
            'old_live_logprob_mean_abs_by_step':[x['old_live_check_ticket_mean_abs_lprobs'] for x in steps],
            'clip_fraction_by_step':[x['updates'][0]['clipped_token_fraction'] for x in steps],
            'train_policy_kl_by_step':[x['updates'][0]['kl_behavior_nats'] for x in steps],
            'max_peak_reserved_bytes':max(x['memory']['peak_reserved_bytes'] for x in steps),
            'independent_decode_regrade':decode is not None,'summary_sha256':digest(folder/'summary.json')}


def read_eval(run, arm, dev, grade, training_summary, *, gpu_uuid=GPU_UUID, eval_folder=None):
    folder = eval_folder if eval_folder is not None else run / 'eval' / arm
    path = folder / 'contract.json'
    contract, summary = read_json(path), read_json(folder/'summary.json')
    overlay = contract['physical_bf16_overlay']
    sentinel = contract['certainty_sentinel']
    reference = sentinel['fp32_reference']
    if (contract['arm']!=arm or contract['dev_sha256']!=DEV_SHA or contract['model_sha256']!=MODEL_SHA
            or contract['tokenizer_sha256']!=TOKENIZER_SHA or contract['gpu_uuid']!=gpu_uuid or contract['vllm']!='0.8.5.post1'
            or contract['effective_max_sequences']!=SLOTS or contract['cap']!=MAX_NEW or contract['test_used']
            or contract['seed']!=DECODE_SEED or contract['native_config']['enable_lora']
            or not contract['telemetry'].startswith('same-pass') or sentinel['tickets']!=8
            or reference['vocab_size']!=ORIGINAL_VOCAB or sentinel['observed_committed_tokens']!=sentinel['observed_tokens']
            or any(not 0<=v<=.0001 for k,v in reference['formula_audit'].items() if k.startswith('max_abs'))
            or summary['status']!='COMPLETE' or summary['contract_sha256']!=digest(path)):
        raise ValueError('Native arm changed the exact common scored device, sampler or data')
    if arm == 'base':
        if overlay is not None or contract['adapter'] is not None:
            raise ValueError('Unmodified Base must use the original frozen checkpoint')
    else:
        manifest = run/'merged'/arm/'overlay_manifest.json'
        receipt = read_json(manifest)
        trained_sha = training_summary['summary']['checkpoint_sha256']['checkpoints/peft/adapter_model.safetensors']
        if (overlay['manifest_sha256']!=digest(manifest) or receipt['inputs']['adapter_tensor_sha256']!=trained_sha
                or contract['adapter']['weights_sha256']!=trained_sha
                or len(receipt['targets'])!=7*len(DEPTH[arm] or range(28))):
            raise ValueError('Evaluated merged physical weights changed their exact fitting source or depth')
    modes = {}
    for mode,k,_ in MODES:
        f = folder / f'{mode}.json'
        rec, seal = read_json(f), summary['modes'][mode]
        expected = [(q,slot,DECODE_SEED+4096*slot+q,row['source_row_id'])
                    for q,row in enumerate(dev) for slot in range(k)]
        rows = rec['rows']
        if (seal['receipt_sha256']!=digest(f) or rec['status']!='COMPLETE' or rec['arm']!=arm or rec['mode']!=mode
                or rec['preemptions']!=0 or seal['preemptions']!=0 or not rec['service_wall_s']>0
                or rec['service_wall_s']!=seal['service_wall_s']
                or sum(r['tokens'] for r in rows)!=rec['generated_tokens'] or rec['generated_tokens']!=seal['generated_tokens']
                or rec['certainty_committed_tokens']!=rec['generated_tokens']
                or not 0<rec['generation_wall_s']<=rec['service_wall_s']
                or [(r['q'],r['slot'],r['seed'],r['source_row_id']) for r in rows]!=expected):
            raise ValueError('Native raw ballot drifted from its frozen timing, seeds, or no-preemption audit')
        grouped = defaultdict(list)
        for r in rows:
            q=r['q']
            if not 0<r['tokens']==len(r['token_ids'])<=MAX_NEW or any(r[k]!=v for k,v in grade(r['text'],dev[q]).items()):
                raise ValueError('Independent official raw-text regrade or native token-ID accounting disagrees')
            point, confidence = r['preanswer_tokens'], r['preanswer_certainty']
            if (not 0<=point<r['tokens'] or (point==0)!=(confidence is None)
                    or confidence is not None and not isfinite(confidence)):
                raise ValueError('The pre-final-answer same-pass certainty boundary is invalid')
            grouped[q].append(r)
        outcomes = [ballot_metrics(grouped[q]) | {'q':q,'source_row_id':dev[q]['source_row_id']} for q in range(64)]
        if outcomes != rec['questions']:
            raise ValueError('Native verifier-coverage or uniform vote summary differs from the raw ballot')
        modes[mode] = seal | {'per_question':outcomes}
    return {'contract':contract,'modes':modes}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=RUN)
    p.add_argument('--support',type=Path,default=OUTPUT/'support120.json')
    p.add_argument('--dev',type=Path,default=SOURCE/'dev64.json')
    p.add_argument('--tokenizer-model',type=Path,help='Optional pinned local Qwen directory to independently decode training tickets')
    p.add_argument('--training-only',action='store_true')
    args = p.parse_args()
    if digest(args.support)!=SUPPORT_SHA or digest(args.dev)!=DEV_SHA:
        raise ValueError('Auditor was given different data panels')
    decode = None
    if args.tokenizer_model:
        from transformers import AutoTokenizer
        if digest(args.tokenizer_model/'tokenizer.json')!=TOKENIZER_SHA:
            raise ValueError('Auditor was given a different tokenizer')
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_model,local_files_only=True)
        decode = lambda ids:tokenizer.decode(ids,skip_special_tokens=True)
    support = {q['source_row_id']:q for q in read_json(args.support)['support']}
    dev = read_json(args.dev)['dev']
    ids = [q['source_row_id'] for q in dev]
    if set(support) & set(ids):
        raise ValueError('Audited support and dev inputs overlap')
    fits = {arm:training(args.run/'fit'/arm,arm,24,support,decode) for arm in DEPTH
            if (args.run/'fit'/arm/'summary.json').is_file()}
    smoke = training(args.run/'smoke/last2','last2',2,support,decode)
    result = {'scope':'Countdown frozen support 120 and independent dev64 only','test_used':False,'smoke_last2':smoke,
              'fits':fits,'official_reward_sha256':OFFICIAL_REWARD_SHA,'auditor_sha256':digest(__file__)}
    manifests = {a: args.run/'merged'/a/'overlay_manifest.json' for a in DEPTH}
    result['physical_merge_fidelity'] = {a:merge_fidelity(read_json(f)) | {'manifest_sha256':digest(f)}
                                         for a,f in manifests.items() if f.is_file()}
    if args.training_only:
        atomic_json(args.run/'training_audit.json',result)
        return
    arms = {a:read_eval(args.run,a,dev,judges()[1],fits.get(a)) for a in ('base',*DEPTH)}
    pairs = {}
    for mode,_,_ in MODES:
        fields = ('winner_correct','official_verified_coverage','official_plurality_representative_correct')
        pairs[mode] = {arm:{field:paired_outcomes([q[field] for q in x['modes'][mode]['per_question']],
                          [q[field] for q in arms['base']['modes'][mode]['per_question']],ids) for field in fields}
                       for arm,x in arms.items() if arm!='base'}
    result |= {'status':'COMPLETE','arms':arms,'paired_vs_base':pairs}
    atomic_json(args.run/'audited_summary.json',result)
    lines = ['# Countdown GRPO on a single RTX 3090','',
             '| Arm | Optimizer updates | On-policy draws | Train GPU-s | K1 verify-first | K4 verify-first | K10 verify-first | K10 GPU-s | K10 tokens | K10 Δ vs Base |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm,x in arms.items():
        fit=fits.get(arm)
        k1,k4,k10=(x['modes'][m] for m,_,_ in MODES)
        delta=pairs['sample_k10'].get(arm,{}).get('official_verified_coverage')
        diff='—' if delta is None else f"{delta['accuracy_delta_pp']:+.2f} [{delta['paired_bootstrap_95_pp'][0]:+.2f}, {delta['paired_bootstrap_95_pp'][1]:+.2f}] pp"
        tr='— | — | —' if fit is None else f"24 | 960 | {fit['summary']['timing']['wall_s']:.2f}"
        lines.append(f"| {arm} | {tr} | {k1['official_verify_first_pct']:.2f}% | {k4['official_verify_first_pct']:.2f}% | "
                     f"{k10['official_verify_first_pct']:.2f}% | {k10['service_wall_s']:.2f} | {k10['generated_tokens']:,} | {diff} |")
    lines += ['', '| Arm | K10 certainty tie official accuracy | Offline verify calls before / after certainty sort | '
              'Offline verify tokens before / after certainty sort | Plain / observed eight-ticket GPU-s | Identical draws |',
              '|---|---:|---:|---:|---:|---:|']
    for arm,x in arms.items():
        k10=x['modes']['sample_k10']; t=x['contract']['certainty_sentinel']
        lines.append(f"| {arm} | {k10['certainty_tie_official_pct']:.2f}% | "
                     f"{k10['offline_chronological_verify_mean_calls']:.2f} / {k10['offline_certainty_verify_mean_calls']:.2f} | "
                     f"{k10['offline_chronological_verify_tokens']:,} / {k10['offline_certainty_verify_tokens']:,} | "
                     f"{t['plain_service_s']:.2f} / {t['observed_service_s']:.2f} | {t['same_token_ids']}/{t['tickets']} |")
    lines += ['', '| Arm | Scoped weights that change after BF16 merge | FP32 delta RMS | BF16 rounding RMS |',
              '|---|---:|---:|---:|']
    for arm,v in result['physical_merge_fidelity'].items():
        lines.append(f"| {arm} | {100*v['changed_fraction']:.2f}% | {v['ideal_fp32_delta_rms']:.3e} | "
                     f"{v['bf16_rounding_rms']:.3e} |")
    lines += ['', 'All scored arms use the same conservative 64-sequence window with no native scheduler preemptions. '
              'GPU-s measure complete native generation with original-vocabulary Triton certainty on physically '
              'merged BF16 checkpoints. The unscored eight-ticket plain/observed timing runs after a separate '
              'observer warm-up and FP32 reference check. An instrumentation-only timing comparison requires identical '
              'sampled draws. The verifier and certainty policies replay the complete recorded '
              'ballots. Online verification stopping was not timed.']
    tmp=args.run/'RESULT.tmp'
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(args.run/'RESULT.md')


if __name__ == '__main__':
    main()
