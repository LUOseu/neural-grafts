#!/usr/bin/env python3
"""Audit the isolated Countdown fit, exact calibration and native dev64 receipts."""

from collections import defaultdict
from math import isclose, isfinite
from pathlib import Path
from statistics import mean
import argparse

from audit_turn38_countdown import OFFICIAL_REWARD_SHA, REWARD, paired_outcomes
from formal_discovery import atomic_json, digest, read_json
from turn38_countdown import GPU_UUID, MAX_NEW, MODEL_SHA, score_bank, scoring
from turn37_peft_dpo import PEFT_COMMIT
from turn39_countdown import DEV_SHA, HERE, SUPPORT_SHA, TARGET
from turn39_countdown_eval import ARMS, DECODE_SEED, MODES, certainty_comparison


RUN = HERE / 'gpu_runs/method_sprint/bks/turn39_countdown'
BANK = HERE / 'gpu_runs/method_sprint/turn39_countdown_source/training_bank.json'
SOURCE = HERE / 'gpu_runs/method_sprint/turn38_countdown_source'
ARCHIVE = HERE / 'bks@CLUSTER_HOST_REDACTEDhrift_method_sprint/contrastive_v1/judge'


def in_band(values):
    if len(values) != 10 or not all(isfinite(v) and v >= 0 for v in values):
        return False
    return TARGET[0] <= mean(values) <= TARGET[1]


def validate_calibration(train, bank, merged):
    fit = {r['q'] for r in bank['train_questions']}
    cal = {r['q'] for r in bank['calibration_questions']}
    if fit & cal:
        raise ValueError('Fit and calibration question IDs overlap')
    plan = bank['calibration_plan']
    counts = tuple(train[k] for k in ('train_questions', 'calibration_questions', 'train_pairs',
                                    'calibration_pairs_not_trained', 'calibration_positions'))
    if (counts != (28, 10, 37, 13, 160) or (len(fit), len(cal)) != (28, 10) or train['test_used']
            or train['calibration_plan'] != plan or {p['q'] for p in plan} != cal or len(plan) != 10
            or any(len(p['positions']) != 16 or len(set(p['positions'])) != 16 for p in plan)):
        raise ValueError('Fit/calibration partition or aligned position plan changed')
    rows = {}
    for arm in ('exit32', 'last2', 'full'):
        receipt = train['arms'][arm]
        values = receipt['exported_per_question_kl']
        if not in_band(values):
            raise ValueError(f'Exact exported calibration KL is out of band for {arm}')
        rows[arm] = {'mean': mean(values), 'by_question': values,
                     'selected_scale': receipt.get('calibration', {}).get('selected_scale')}
    if (merged['status'] != 'PASS' or merged['calibration_plan'] != plan or not in_band(merged['per_question_kl'])
            or not isclose(merged['mean_kl'], mean(merged['per_question_kl']), abs_tol=1e-10)
            or any(not isclose(a, b, abs_tol=1e-9) for a, b in zip(merged['per_question_kl'], rows['last2']['by_question']))):
        raise ValueError('Actual merged BF16 proof differs from frozen Last2 calibration')
    return rows


def support_regrade(bank, grade):
    result = {}
    for panel, expected in [('train_questions', 37), ('calibration_questions', 13)]:
        lengths = []
        for row in bank[panel]:
            pool = {t['member']: t for t in row['tickets']}
            for good, bad in row['pairs']:
                positive, negative = pool[good], pool[bad]
                flags = [grade(ticket['text'], row['puzzle'])['official_correct'] for ticket in (positive, negative)]
                if flags != [True, False]:
                    raise ValueError('A frozen preference pair disagrees with the pinned author verifier')
                lengths.append(positive['tokens'] - negative['tokens'])
        if len(lengths) != expected:
            raise ValueError('The frozen question partition has a different number of verified pairs')
        result[panel] = {'author_regraded_pairs': len(lengths), 'chosen_longer': sum(n > 0 for n in lengths),
                         'chosen_shorter': sum(n < 0 for n in lengths), 'same_length': sum(n == 0 for n in lengths)}
    return result


def native_contract(run, arm, train):
    folder = run / 'arms' / arm
    path = folder / 'contract.json'
    contract = read_json(path)
    stamp = read_json(folder / 'summary.json')
    sentinel = contract['certainty_sentinel']
    reference = sentinel['fp32_reference']
    zero = (contract['arm'] == arm and contract['dev_sha256'] == DEV_SHA and not contract['test_used']
            and contract['training_sha256'] == digest(run / 'training.json') and contract['gpu_uuid'] == GPU_UUID
            and contract['vllm'] == '0.8.5.post1' and contract['decode_seed'] == DECODE_SEED
            and contract['cap'] == MAX_NEW and contract['temperature'] == .3 and contract['top_p'] == .95
            and stamp['status'] == 'COMPLETE' and stamp['contract_sha256'] == digest(path))
    if (not zero or sentinel['tickets'] != 8 or reference['vocab_size'] != 152064
            or not 0 < reference['captured_decode_tokens'] or reference['formula_audit']['same_gpu_token_rows'] < 1
            or any(not 0 <= value <= .0001 for key, value in reference['formula_audit'].items()
                   if key.startswith('max_abs'))):
        raise ValueError('Native dev contract or full-original-vocabulary FP32 certainty proof changed')
    if arm != 'base':
        expected = train['arms'][arm]['checkpoint_sha256']
        if arm == 'exit32':
            expected = {'exit32.pt': expected}
            files = run
        else:
            files = run / arm
        if any(digest(files / name) != value for name, value in expected.items()):
            raise ValueError(f'Checkpoint bytes changed for {arm}')
    return contract, stamp


def recompute_arm(run, arm, mode, k, dev, grade, stamp):
    path = run / 'arms' / arm / f'{mode}.json'
    data = read_json(path)
    rows = data['rows']
    tokens = sum(r['tokens'] for r in rows)
    identity = [(q, slot, DECODE_SEED + 4096 * slot + q, p['source_row_id'])
                for q, p in enumerate(dev) for slot in range(k)]
    if (digest(path) != stamp['receipt_sha256'] or data['status'] != 'COMPLETE' or data['arm'] != arm
            or data['mode'] != mode or data['preemptions'] != 0 or stamp['native_preemptions'] != 0
            or not isclose(data['service_wall_s'], stamp['service_wall_s'])
            or not data['service_wall_s'] >= data['generation_wall_s'] > 0
            or not tokens == data['generated_tokens'] == data['certainty_tokens_aligned'] == stamp['generated_tokens']
            or [(r['q'], r['slot'], r['seed'], r['source_row_id']) for r in rows] != identity):
        raise ValueError(f'Detached native receipt or seed/wall/token drift for {arm}/{mode}')
    groups = defaultdict(list)
    for row in rows:
        q = row['q']
        cert = row['preanswer_certainty']
        if (not 0 < row['tokens'] == len(row['token_ids']) <= MAX_NEW or cert is not None and not isfinite(cert)
                or any(row[key] != value for key, value in grade(row['text'], dev[q]).items())):
            raise ValueError(f'Invalid aligned trajectory or frozen author scorer regrade for {arm}/{mode}/q{q}')
        groups[q].append(row)
    qrows = []
    for q, saved in enumerate(data['questions']):
        group = groups[q]
        derived = score_bank(group) | certainty_comparison(group) | {'q': q, 'source_row_id': dev[q]['source_row_id']}
        if saved != derived:
            raise ValueError('Question-level replay changed the original plurality, verification or certainty policy')
        first = next((row for row in group if row['answer'] and row['answer'] == derived['winner']), None)
        qrows.append(derived | {'official_plurality_representative_correct': bool(first and first['official_correct']),
                              'certainty_changes_selected_answer_group': derived['certainty_tie_answer'] != derived['winner'],
                              'certainty_changes_author_status_within_same_group': (
                                  derived['certainty_tie_answer'] == derived['winner'] and
                                  derived['certainty_tie_author_verified'] != bool(first and first['official_correct'])),
                              'truncated': sum(row['finish_reason'] == 'length' for row in group),
                              'formatted': sum(row['format_valid'] for row in group),
                              'scored_preanswer': sum(row['preanswer_certainty'] is not None for row in group)})
    if len(qrows) != 64:
        raise ValueError('Question receipt denominator changed')
    fields = ('official_verified_coverage', 'official_plurality_representative_correct', 'winner_correct',
              'certainty_tie_author_verified', 'certainty_tie_archival_correct', 'coverage', 'truncated',
              'certainty_changes_selected_answer_group', 'certainty_changes_author_status_within_same_group',
              'formatted', 'scored_preanswer', 'official_verify_first_calls', 'ranked_verify_first_calls',
              'official_verify_first_tokens', 'ranked_verify_first_tokens')
    totals = {f: sum(q[f] for q in qrows) for f in fields}
    return {'questions': qrows, 'counts': totals, 'tokens': tokens, 'preemptions': 0,
            'native_full_ballot_gpu_s': data['service_wall_s'], 'generation_only_gpu_s': data['generation_wall_s'],
            'receipt_sha256': digest(path)}


def audit(run, bank_path, source, archive, reward):
    summary = read_json(run / 'summary.json')
    bank, training = read_json(bank_path), read_json(run / 'training.json')
    merge_path = run / 'merged_last2/overlay_manifest.json'
    merged, merge_manifest = read_json(run / 'materialized_merge_kl.json'), read_json(merge_path)
    dev = read_json(source / 'dev64.json')['dev']
    support = read_json(source / 'support_pairs.json')
    peft_path = bank_path.with_name('peft_source.json')
    peft = read_json(peft_path)
    ids = [r['source_row_id'] for r in dev]
    targets = {f'model.layers.{layer}.self_attn.{proj}_proj.weight' for layer in (26, 27) for proj in ('q', 'v')}
    if (summary['status'] != 'COMPLETE' or summary['test_used'] or len(set(ids)) != 64 or peft['commit'] != PEFT_COMMIT
            or set(ids) & set(support['support_source_ids']) or bank['test_used'] or bank['refit_including_calibration']
            or digest(source / 'dev64.json') != bank['dev_export_sha256'] or bank['dev_export_sha256'] != DEV_SHA
            or digest(source / 'support_pairs.json') != bank['source_support_sha256'] or bank['source_support_sha256'] != SUPPORT_SHA
            or summary['calibration_proof'] != training or summary['materialized_merge'] != merged
            or training['device_uuid'] != GPU_UUID or training['model_config_sha256'] != MODEL_SHA
            or digest(bank_path) != training['train_bank_sha256'] or training['train_bank_sha256'] != merged['train_bank_sha256']
            or digest(merge_path) != merged['overlay_manifest_sha256'] or set(merge_manifest['targets']) != targets):
        raise ValueError('Support, native dev, exact merge or training identities failed validation')
    scale = validate_calibration(training, bank, merged)
    _, grade = scoring(archive, reward)
    verified_pairs = support_regrade(bank, grade)
    briefs, stamps = {}, {}
    for arm in ARMS:
        briefs[arm], stamps[arm] = native_contract(run, arm, training)
        if summary['native_contracts'][arm] != briefs[arm]:
            raise ValueError('Main native summary does not match per-arm contract')
    if len({a['effective_max_sequences'] for a in briefs.values()}) != 1:
        raise ValueError('Actual safe batch geometry differs')
    modes = {}
    for mode, k, _ in MODES:
        arms = {a: recompute_arm(run, a, mode, k, dev, grade, stamps[a]['modes'][mode]) for a in ARMS}
        fields = ('official_verified_coverage', 'official_plurality_representative_correct', 'winner_correct')
        pair = {a: {f: paired_outcomes([q[f] for q in r['questions']],
                                     [q[f] for q in arms['base']['questions']], ids) for f in fields}
                for a, r in arms.items() if a != 'base'}
        certainty = {a: paired_outcomes([q['certainty_tie_author_verified'] for q in r['questions']],
                                       [q['official_plurality_representative_correct'] for q in r['questions']], ids)
                     for a, r in arms.items()}
        depth = {f: paired_outcomes([q[f] for q in arms['full']['questions']],
                                   [q[f] for q in arms['last2']['questions']], ids) for f in fields}
        for name, arm in arms.items():
            saved = summary['modes'][mode][name]
            if not (saved['service_wall_s'] == arm['native_full_ballot_gpu_s'] and saved['generated_tokens'] == arm['tokens']
                    and saved['official_coverage_pct'] == arm['counts']['official_verified_coverage'] * 100 / 64
                    and saved['receipt_sha256'] == arm['receipt_sha256']):
                raise ValueError('Main quality/timing readout differs from arm receipt')
        modes[mode] = {'arms': arms, 'paired_arm_minus_base': pair, 'paired_full_minus_last2': depth,
                       'paired_certainty_tie_minus_chronological': certainty}
    repeat_path = run / 'full_lora_repeatability.json'
    repeat = read_json(repeat_path) if repeat_path.exists() else None
    if repeat is not None and (repeat['test_used'] or repeat['dev_sha256'] != DEV_SHA
            or repeat['main_summary_sha256'] != digest(run / 'summary.json')
            or repeat['main_full_contract_sha256'] != digest(run / 'arms/full/contract.json')
            or repeat['seed_schedule'] != [DECODE_SEED + q for q in range(8)]
            or set(repeat['rows']) != {'plain_a', 'plain_b', 'observed'} or
            any(p['native_preemptions'] or len(p['ticket_token_ids_sha256']) != 8 for p in repeat['rows'].values())):
        raise ValueError('The follow-up plain/plain/observed diagnostic detached from the main Full run')
    return {'status': 'COMPLETE', 'scope': 'Isolated Countdown support fit and dev64 only', 'test_used': False,
            'bank_sha256': digest(bank_path), 'support_sha256': SUPPORT_SHA, 'dev_sha256': DEV_SHA,
            'official_judge_sha256': OFFICIAL_REWARD_SHA, 'summary_sha256': digest(run / 'summary.json'),
            'official_peft_commit': peft['commit'], 'official_peft_source_receipt_sha256': digest(peft_path),
            'auditor_sha256': digest(__file__), 'calibration': scale, 'materialized_merge': merged,
            'training': training, 'independent_support_regrade': verified_pairs, 'contracts': briefs, 'modes': modes,
            'posthoc_full_lora_repeatability': repeat}


def render(result):
    contract = result['contracts']['base']
    rows = ['# Turn39 Countdown output adaptation at matched isolated KL', '',
            'The fit used 37 verified pairs across 28 support questions. Scale calibration used 160 fixed positions '
            'from 10 disjoint support questions, with the final checkpoints evaluated on the 64 independent dev puzzles.',
            'The two adapter arms use an upstream official PEFT checkout at '
            f"`{result['official_peft_commit']}`. KL calibration uses Transformers BF16/SDPA on saved prefixes. "
            'Serving uses vLLM V0.', '',
            '| Arm | Exact mean raw full-vocabulary KL | Scale |', '|---|---:|---:|']
    for arm, data in result['calibration'].items():
        rows.append(f"| {arm} | {data['mean']:.6f} | {data['selected_scale']:.3g} |")
    rows += ['', f"Only four q/v matrices in the final two blocks changed in the physically merged arm. Its saved "
             f"BF16 tensors reproduced a mean KL of {result['materialized_merge']['mean_kl']:.6f} nats. "
             f"All arms used the same RTX 3090 and safe request window of {contract['effective_max_sequences']}.", '',
             '| Mode | Arm | Ordinary plurality | Author verify-first | Certainty-tie author accuracy | Tokens | Measured GPU-s | Preemptions |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for mode, replay in result['modes'].items():
        for arm, item in replay['arms'].items():
            c = item['counts']
            rows.append(f"| {mode} | {arm} | {100*c['winner_correct']/64:.2f}% | "
                        f"{100*c['official_verified_coverage']/64:.2f}% | {100*c['certainty_tie_author_verified']/64:.2f}% | "
                        f"{item['tokens']:,} | {item['native_full_ballot_gpu_s']:.2f} | {item['preemptions']} |")
    rows += ['', '| Mode | Arm | Author verify-first Δ vs Base [question-paired 95% CI] | Gains / losses |',
             '|---|---|---:|---:|']
    for mode, replay in result['modes'].items():
        for arm, item in replay['paired_arm_minus_base'].items():
            r = item['official_verified_coverage']; lo, hi = r['paired_bootstrap_95_pp']
            rows.append(f"| {mode} | {arm} | {r['accuracy_delta_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}] pp | {r['rescued']} / {r['lost']} |")
    rows += ['', '| Mode | Arm | Chronological verify calls / tokens | Certainty-ranked verify calls / tokens | Cap hits |',
             '|---|---|---:|---:|---:|']
    for mode, replay in result['modes'].items():
        for arm, item in replay['arms'].items():
            c = item['counts']
            rows.append(f"| {mode} | {arm} | {c['official_verify_first_calls']/64:.2f} / "
                        f"{c['official_verify_first_tokens']:,} | {c['ranked_verify_first_calls']/64:.2f} / "
                        f"{c['ranked_verify_first_tokens']:,} | {c['truncated']} |")
    rows += ['', '| Arm | Original-vocabulary Triton reference rows | Maximum absolute FP32 error | Plain / same-pass GPU-s on 8 unscored tickets | Same draws |',
             '|---|---:|---:|---:|---:|']
    for arm, info in result['contracts'].items():
        s = info['certainty_sentinel']; ref = s['fp32_reference']['formula_audit']
        error = max(v for k,v in ref.items() if k.startswith('max_abs'))
        rows.append(f"| {arm} | {ref['same_gpu_token_rows']} | {error:.3g} | {s['plain_service_s']:.2f} / "
                    f"{s['same_pass_service_s']:.2f} | {s['same_token_ids']}/{s['tickets']} |")
    repeat = result['posthoc_full_lora_repeatability']
    if repeat:
        comp = repeat['same_seed_repeatability']
        rows += ['', 'The bounded Full PEFT follow-up reused the original eight prompts without scoring. '
                 f"The two plain executions matched {comp['plain_vs_plain']['identical_tickets']}/8 draws. "
                 f"Adding the observer matched {comp['first_plain_vs_observed']['identical_tickets']}/8 and "
                 f"{comp['second_plain_vs_observed']['identical_tickets']}/8 against the first and second plain runs."]
    rows += ['', 'The measured GPU-s cover complete native generation with same-pass certainty. Certainty readout '
             'is validated against PyTorch over the original vocabulary. The ranking uses the committed prefix '
             'before the final complete answer tag. Certainty-based verify ordering and call/token '
             'counts replay complete ballots and have no independent online wall-time measurement. The '
             'eight-ticket timing sentinel is a small paired integration check. Certainty can switch the raw '
             'representative within an unchanged plurality group. The JSON distinguishes those author-score changes '
             'from changes to the selected normalized answer itself.']
    return '\n'.join(rows) + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key, value in [('run', RUN), ('bank', BANK), ('source', SOURCE), ('archive', ARCHIVE), ('reward', REWARD)]:
        p.add_argument(f'--{key}', type=Path, default=value)
    args = p.parse_args()
    result = audit(args.run, args.bank, args.source, args.archive, args.reward)
    atomic_json(args.run / 'audited_summary.json', result)
    temporary = args.run / 'RESULT.tmp'
    temporary.write_text(render(result))
    temporary.replace(args.run / 'RESULT.md')


if __name__ == '__main__':
    main()
