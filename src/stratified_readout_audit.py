#!/usr/bin/env python3
"""Use fixed reader scores and chronological ballots to explain vote changes by outcome."""

import argparse
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np

from contrastive_spectral import grouped_vote
from formal_discovery import atomic_json, digest, read_json
from level5_locked_native import locked_questions, replay_bank, verified_arm_bank
from level5_locked_readout import cross_batch_audit
from math_pilot_audit import auc, auc_summary, bootstrap

HERE = Path(__file__).resolve().parent
SPRINT = HERE / 'gpu_runs/method_sprint'
MATH = SPRINT / 'bks/math_l5_locked_turn29_track1'
CALIBRATION = HERE / 'locked_turn29/track1/certainty_support_calibration.json'
LLAMA = SPRINT / 'bks/math_l5_locked_turn31_llama_replication'
LLAMA_PROTOCOL = HERE / 'locked_turn29/turn31_llama_replication/protocol.json'
LOCKED_MANIFEST = HERE / 'locked_turn29/inputs/math_l5_locked256_turn29.json'
PARENT_PROTOCOL = HERE / 'locked_turn29/inputs/math_l5_locked_protocol_turn29.json'
CERTAINTY = 'pre_boxed_self_certainty'
COUNTDOWN = SPRINT / 'bks/contrastive_countdown'
STRATA = ('all_correct', 'all_wrong', 'mixed_mv_win', 'mixed_agg_loss')
MATH_READERS = ('pre_boxed_self_certainty', 'pre_boxed_mean_logprob', 'full_self_certainty', 'full_mean_logprob')


def structure(answers, correct):
    counts = Counter(answer for answer in answers if answer)
    labels = {}
    for answer, flag in zip(answers, correct):
        if (not answer and flag) or (answer and labels.setdefault(answer, bool(flag)) != flag):
            raise ValueError('Frozen normalized answer group has inconsistent truth or correct abstention')
    ordered = counts.most_common()
    top = ordered[0][1] if ordered else 0
    winners = [a for a, n in ordered if n == top]
    winner = winners[0] if winners else ''
    winner_correct = bool(labels.get(winner))
    top_wrong = next((a for a, _ in ordered if not labels[a]), None)
    top_wrong_keys = [a for a, n in ordered if top_wrong and n == counts[top_wrong] and not labels[a]]
    correct_lead = max((n for a, n in ordered if labels[a]), default=None)
    correct_wrong_margin = correct_lead - counts[top_wrong] if correct_lead is not None and top_wrong else None
    stratum = ('all_correct' if all(correct) else 'all_wrong' if not any(correct) else
               'mixed_mv_win' if winner_correct else 'mixed_agg_loss')
    return {'winner': winner, 'winner_correct': winner_correct, 'winners': winners,
            'answer_groups': dict(ordered), 'plurality_margin': top - ordered[1][1] if len(ordered) > 1 else None,
            'valid_answer_groups': len(ordered), 'correct_ballots': sum(correct), 'top_wrong': top_wrong,
            'top_wrong_keys': top_wrong_keys, 'correct_minus_top_wrong_vote_count': correct_wrong_margin,
            'abstentions': sum(not a for a in answers), 'stratum': stratum}


def score_summary(values, correct, answers, top_wrong, tied_wrong=()):
    values = np.asarray(values, dtype=float)
    correct = np.asarray(correct, dtype=bool)
    answers = np.asarray(answers, dtype=object)
    finite = np.isfinite(values)
    good, bad = finite & correct, finite & ~correct
    cluster = bad & (answers == top_wrong) if top_wrong else np.zeros(len(values), dtype=bool)
    eligible = finite & (answers != '')
    means = [values[bad & (answers == answer)].mean() for answer in tied_wrong if (bad & (answers == answer)).any()]
    pooled_ties = bad & np.isin(answers, tied_wrong)
    return {'finite': int(finite.sum()), 'correct_finite': int(good.sum()), 'wrong_finite': int(bad.sum()),
            'top_wrong_finite': int(cluster.sum()),
            'auc': auc(values[finite], correct[finite]) if good.any() and bad.any() else None,
            'auc_valid_answers_only': auc(values[eligible], correct[eligible])
            if (eligible & correct).any() and (eligible & ~correct).any() else None,
            'correct_minus_top_wrong_mean': float(values[good].mean() - values[cluster].mean())
            if good.any() and cluster.any() else None,
            'correct_minus_top_wrong_max_confidence_tie': float(values[good].mean() - max(means))
            if good.any() and means else None,
            'correct_minus_top_wrong_pool_tied_groups': float(values[good].mean() - values[pooled_ties].mean())
            if good.any() and pooled_ties.any() else None,
            'correct_minus_all_wrong_mean': float(values[good].mean() - values[bad].mean())
            if good.any() and bad.any() else None}


def effect(values):
    values = list(values)
    return {'questions': len(values), 'mean': float(np.mean(values)) if values else None,
            'question_bootstrap_95': bootstrap(values) if len(values) > 1 else None}


def key_of(subgroup, feature, measure):
    return {row['q']: row['readers'][feature][measure] for row in subgroup
            if row['readers'][feature][measure] is not None}


def summarize_subgroup(questions, readers):
    counts = dict(Counter(r['stratum'] for r in questions))
    scores = {}
    for reader in readers:
        data = [r['readers'][reader] for r in questions]
        scores[reader] = {'missing_tickets': sum(r['ballots'] - summary['finite'] for r, summary in zip(questions, data)),
                          'correct_missing_tickets': sum(r['correct_ballots'] - summary['correct_finite']
                                                         for r, summary in zip(questions, data)),
                          'auc_observed': auc_summary(key_of(questions, reader, 'auc')),
                          'auc_common_observed': auc_summary(key_of(questions, reader, 'auc_common')),
                          'auc_valid_answers_only': auc_summary(key_of(questions, reader, 'auc_valid_answers_only')),
                          **{measure: effect(key_of(questions, reader, measure).values()) for measure in (
                              'correct_minus_top_wrong_mean', 'correct_minus_top_wrong_max_confidence_tie',
                              'correct_minus_top_wrong_pool_tied_groups', 'correct_minus_all_wrong_mean')}}
    policy = {}
    for name in questions[0]['policies'] if questions else ():
        delta = [row['policies'][name]['correctness_delta'] for row in questions]
        rescues, lost = delta.count(1), delta.count(-1)
        discordant = rescues + lost
        p = min(1., 2 * sum(comb(discordant, i) for i in range(min(rescues, lost) + 1)) / 2 ** discordant)
        policy[name] = {'rescues': rescues, 'lost': lost, 'exact_two_sided_sign_p': p,
                        'changed_answers': sum(r['policies'][name]['changed'] for r in questions),
                        'delta_pp': effect(100 * value for value in delta)}
        if name in scores:
            both = [(row['readers'][name]['correct_minus_top_wrong_mean'], outcome)
                    for row, outcome in zip(questions, delta)
                    if row['readers'][name]['correct_minus_top_wrong_mean'] is not None]
            policy[name]['confidence_gap_vs_correctness_delta_pearson'] = (
                float(np.corrcoef(np.asarray(both).T)[0, 1]) if len(both) > 1 and min(np.std(both, axis=0)) > 0 else None)
            policy[name]['gap_available_questions'] = len(both)
    return {'questions': len(questions), 'qids': [row['q'] for row in questions], 'strata_counts': counts,
            'readers': scores, 'policy_deltas': policy}


def audit(bank, scorer_rows, readers, policies, expected_uniform):
    if len(bank) != len(scorer_rows):
        raise ValueError('Score and ballot banks disagree on question count')
    questions = []
    for q, (ballots, observed_scores) in enumerate(zip(bank, scorer_rows)):
        answers, correct = [row['answer'] for row in ballots], [row['correct'] for row in ballots]
        scores = {feature: [row[feature] for row in observed_scores] for feature in readers}
        common = np.logical_and.reduce([np.isfinite(np.asarray(values, float)) for values in scores.values()])
        info = structure(answers, correct)
        if info['winner'] != expected_uniform['winner'][q] or info['winner_correct'] != expected_uniform['wins'][q]:
            raise ValueError(f'Raw chronological uniform winner disagrees with frozen results at q={q}')
        per_reader = {}
        for feature, values in scores.items():
            per_reader[feature] = score_summary(values, correct, answers, info['top_wrong'], info['top_wrong_keys'])
            comparable = np.asarray(values, dtype=float)
            per_reader[feature]['auc_common'] = score_summary(np.where(common, comparable, np.nan), correct,
                                                              answers, info['top_wrong'])['auc']
        weighted = {}
        for method, result in policies.items():
            answer = result['winner'][q]
            changed = answer != info['winner']
            weighted[method] = {'winner': answer, 'changed': changed,
                                'correctness_delta': int(result['wins'][q]) - int(info['winner_correct']),
                                'ties_broken_within_top': changed and answer in info['winners'],
                                'overturned_plurality': changed and answer not in info['winners']}
        questions.append({'q': q, 'ballots': len(ballots), **info, 'readers': per_reader, 'policies': weighted})
    groups = {'all': questions, 'all_mixed': [r for r in questions if r['stratum'].startswith('mixed')],
              **{name: [r for r in questions if r['stratum'] == name] for name in STRATA}}
    for tag in ('all_mixed', 'mixed_agg_loss', 'mixed_mv_win'):
        rows = groups[tag]
        groups[f'{tag}/correct_wrong_gap_le2'] = [row for row in rows if row['correct_minus_top_wrong_vote_count'] is not None
                                                and abs(row['correct_minus_top_wrong_vote_count']) <= 2]
        for name, predicate in (
            ('vote_tied', lambda margin: margin == 0),
            ('near_tie_le2', lambda margin: margin is not None and margin <= 2),
            ('unique_lead_1to2', lambda margin: margin is not None and 1 <= margin <= 2),
            ('clear_lead_gt2', lambda margin: margin is not None and margin > 2),
            ('one_or_no_valid_group', lambda margin: margin is None),
        ):
            groups[f'{tag}/{name}'] = [row for row in rows if predicate(row['plurality_margin'])]
    return {'groups': {name: summarize_subgroup(rows, readers) for name, rows in groups.items()}, 'questions': questions}


def cross_slots(bank, scorer_rows, readers):
    directions = {}
    matches = {tag: {feature: {} for feature in readers} for tag in STRATA[2:]}
    for phase, name in enumerate(('even_stratifies_odd_scores', 'odd_stratifies_even_scores')):
        assignments = {tag: [] for tag in STRATA[2:]}
        values = {tag: {feature: {} for feature in readers} for tag in STRATA[2:]}
        for q, (ballots, scores) in enumerate(zip(bank, scorer_rows)):
            label_slots = ballots[phase::2]
            observe_slots = ballots[(1-phase)::2]
            observe_scores = scores[(1-phase)::2]
            observed = [r['correct'] for r in observe_slots]
            if all(observed) or not any(observed):
                continue
            tag = structure([r['answer'] for r in label_slots], [r['correct'] for r in label_slots])['stratum']
            if tag not in assignments:
                continue
            assignments[tag].append(q)
            for feature in readers:
                value = score_summary([r[feature] for r in observe_scores], observed,
                                      [r['answer'] for r in observe_slots], None)['auc']
                if value is not None:
                    values[tag][feature][q] = value
                    matches[tag][feature].setdefault(q, []).append(value)
        directions[name] = {tag: {'questions': len(qids), 'qids': qids,
                                  'readers': {feature: auc_summary(by_q)
                                              for feature, by_q in values[tag].items()}}
                            for tag, qids in assignments.items()}
    # Average a question's two directions when it falls in the same stratum twice.
    combined = {tag: {feature: auc_summary({q: float(np.mean(vals)) for q, vals in by_q.items()})
                      for feature, by_q in candidate.items()} for tag, candidate in matches.items()}
    return {'scope': 'Both half-banks must have mixed raw correctness. Strata and measured scores use disjoint slots. '
                     'Each combined bootstrap uses question means within the indicated stratum.',
            'directions': directions, 'combined': combined}


def support_crosscheck(source, calibration):
    support_archive = read_json(source / 'summary.json')
    values, coordinates = [], set()
    for stem, hashes in support_archive['covered_file_hashes'].items():
        path = source / 'ballots' / f'{stem}.json'
        if digest(path) != hashes['ballots_sha256']:
            raise ValueError(f'Frozen calibration raw receipt changed at {path}')
        rows = read_json(path)['rows']
        for row in rows:
            key = row['q'], row['member']
            if key in coordinates:
                raise ValueError(f'Repeated frozen support ballot at {path}')
            coordinates.add(key)
            values.append(row['outcomes']['2048']['pre_boxed_self_certainty'])
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    if (coordinates != {(q, member) for q in range(120) for member in range(8)}
            or (values.size, int(finite.sum())) != (calibration['count'], calibration['finite'])
            or not np.allclose([values[finite].mean(), values[finite].std()],
                               [calibration['support_mean'], calibration['support_std']], rtol=1e-12, atol=0)):
        raise ValueError('Original MATH support scores do not reproduce the frozen MATH calibration')
    return {'verified_ballots': int(values.size), 'finite': int(finite.sum()),
            'support_mean': float(values[finite].mean()), 'support_population_std': float(values[finite].std())}


def llama_support_crosscheck(root, calibration, protocol_path):
    from llama_locked_replication import load_calibration, support_calibration, support_prompts

    protocol = read_json(protocol_path)
    calibration_path = root / 'support_calibration.json'
    if calibration != load_calibration(calibration_path, protocol, digest(protocol_path)):
        raise ValueError('Llama support calibration differs from frozen release')
    support_path = protocol_path.with_name('support_prompts120.json')
    approved = support_prompts(support_path, protocol['support_manifest_sha256'])
    support = root / 'support_native'
    contract = read_json(support / 'contract.json')
    summary_path = support / 'summary.json'
    summary = read_json(summary_path)
    prompt_path = support / 'prompt_ids.json'
    feature_path = root / 'support_certainty_receipts.json'
    scores = read_json(feature_path)
    if (contract['support_only'] is not True or contract['freeze_sha256'] != digest(protocol_path)
            or contract['support_sha256'] != digest(support_path) or summary['status'] != 'COMPLETE'
            or summary['prompt_ids_sha256'] != digest(prompt_path)
            or read_json(prompt_path)['question_ids'] != [r['source_row_id'] for r in approved]
            or scores['support_bank_sha256'] != digest(summary_path)):
        raise ValueError('Llama support-only score provenance mismatch')
    tickets = {}
    for name, sha in summary['receipt_sha256'].items():
        path = support / 'receipts' / name
        if digest(path) != sha:
            raise ValueError(f'Llama native support receipt changed: {path}')
        for row in read_json(path)['rows']:
            key = row['q'], row['slot']
            if key in tickets or row['tokens'] != len(row['token_ids']):
                raise ValueError(f'Invalid Llama support ballot: {path}')
            tickets[key] = row['tokens']
    score_tickets = [(r['q'], r['slot'], r['tokens']) for r in scores['rows']]
    expected = {(q, slot) for q in range(len(approved)) for slot in range(protocol['support_generation']['draws'])}
    if (set(tickets) != expected or len(score_tickets) != len(tickets)
            or sorted(score_tickets) != sorted((q, slot, tokens) for (q, slot), tokens in tickets.items())
            or not all(r['decoded_text_exact_match'] for r in scores['rows'])):
        raise ValueError('Llama support score coordinates do not match original token stream')
    observed = support_calibration([r[CERTAINTY] for r in scores['rows']], len(tickets))
    if (any(observed[k] != calibration[k] for k in ('count', 'finite', 'beta', 'scale', 'score_clip', 'missing'))
            or not np.allclose([observed['support_mean'], observed['support_std']],
                               [calibration['support_mean'], calibration['support_std']], rtol=1e-12, atol=0)):
        raise ValueError('Original Llama support scores do not reproduce frozen population moments')
    return {'verified_ballots': observed['count'], 'finite': observed['finite'],
            'support_mean': observed['support_mean'], 'support_population_std': observed['support_std'],
            'support_only': True, 'labels_used': False,
            'support_manifest_sha256': digest(support_path),
            'support_archive_summary_sha256': digest(summary_path),
            'support_archive_contract_sha256': digest(support / 'contract.json'),
            'support_certainty_receipts_sha256': digest(feature_path),
            'native_support_receipts_sha256': summary['receipt_sha256'],
            'question_ids': [r['source_row_id'] for r in approved]}


def frozen_cisc(path, native_root, native, bank, question_ids):
    summary = path / 'summary.json'
    if not summary.is_file():
        return {'status': 'PENDING', 'receipts_on_disk': len(list((path / 'receipts').glob('*.json')))}
    archived = read_json(summary)
    if (archived['status'] != 'COMPLETE' or archived['native_summary_sha256'] != digest(native_root / 'summary.json')
            or archived['source_k20_summary_sha256'] != native['arm_summary_sha256']['20']
            or archived['manifest_sha256'] != native_root_manifest(native_root)):
        raise ValueError('CISC is not paired with the unchanged native K20 bank')
    flags, winners, rows = [], [], []
    for q, (source_id, tickets) in enumerate(zip(question_ids, bank)):
        receipt = path / 'receipts' / f'{q:04}.json'
        if digest(receipt) != archived['receipt_sha256'][receipt.name]:
            raise ValueError(f'Mismatched official confidence receipt at {receipt}')
        row = read_json(receipt)['result']
        if (row['source_row_id'] != source_id or len(row['ballots']) != len(tickets)
                or any((a['normalized_key'], a['normalized_correct']) != (b['answer'], b['correct'])
                       for a, b in zip(row['ballots'], tickets)) or row != archived['results'][q]):
            raise ValueError(f'Official CISC ballots are not ordered like the native bank at q={q}')
        rows.append([{'cisc_p_true': ballot['p_true']} for ballot in row['ballots']])
        flags.append(row['normalized']['cisc_correct'])
        winners.append(row['normalized']['cisc'])
    return {'status': 'COMPLETE', 'cisc_receipts_sha256': archived['receipt_sha256'],
            'cisc_summary_sha256': digest(summary), 'scores': rows,
            'policy': {'wins': flags, 'winner': [winner or '' for winner in winners]}}


def native_root_manifest(root):
    return read_json(root / 'contract.json')['manifest_sha256']


def winner_change_summary(changes, reader):
    flags = [r['policies'][reader] for r in changes]
    return {'strict_top_vote_ties': sum(r['plurality_margin'] == 0 for r in changes),
            'within_tied_original_leaders': sum(r['ties_broken_within_top'] for r in flags),
            'changed_answers': len(changes), 'correctness_changes': sum(bool(r['correctness_delta']) for r in flags),
            'correctness_changes_within_tied_original_leaders': sum(
                bool(r['correctness_delta']) and r['ties_broken_within_top'] for r in flags)}


def math_audit(root, calibration_path, support, *, llama_protocol=None):
    native_root, readout = root / 'native', root / 'readout'
    native, prior = read_json(native_root / 'summary.json'), read_json(readout / 'summary.json')
    contract = read_json(native_root / 'contract.json')
    calibration = read_json(calibration_path)
    if (native['status'] != 'COMPLETE' or native['authoritative_readout_bank'] != 'K20' or prior['status'] != 'COMPLETE'
            or prior['native_summary_sha256'] != digest(native_root / 'summary.json')
            or prior['native_k20_summary_sha256'] != native['arm_summary_sha256']['20']
            or prior['protocol_sha256'] != contract['freeze_sha256'] or prior['manifest_sha256'] != contract['manifest_sha256']
            or prior['calibration_sha256'] != digest(calibration_path) or calibration['freeze_sha256'] != contract['freeze_sha256']):
        raise ValueError('Native/readout provenance mismatch')
    prompt_path = native_root / 'native_prompt_ids.json'
    if digest(prompt_path) != native['native_prompt_ids_sha256']:
        raise ValueError('Locked native prompt IDs were changed')
    question_ids = read_json(prompt_path)['question_ids']
    provenance = {'native_prompt_ids_sha256': digest(prompt_path), 'protocol_sha256': prior['protocol_sha256']}
    if llama_protocol is None:
        if (calibration['archive_contract_sha256'] != digest(support / 'contract.json')
                or calibration['archive_summary_sha256'] != digest(support / 'summary.json')
                or question_ids != contract['question_ids']):
            raise ValueError('Qwen locked IDs or support provenance mismatch')
        support_verified = support_crosscheck(support, calibration)
        provenance |= {name: calibration[src] for name, src in (
            ('support_archive_summary_sha256','archive_summary_sha256'),
            ('support_archive_contract_sha256','archive_contract_sha256'))}
    else:
        protocol = read_json(llama_protocol)
        reader_contract = read_json(readout / 'contract.json')
        if (digest(llama_protocol) != contract['freeze_sha256']
                or protocol['parent_protocol_sha256'] != digest(PARENT_PROTOCOL)
                or protocol['locked_manifest_sha256'] != digest(LOCKED_MANIFEST)
                or protocol['locked_manifest_sha256'] != contract['manifest_sha256']
                or question_ids != [r['source_row_id'] for r in locked_questions(LOCKED_MANIFEST)]
                or any(digest(HERE / name) != sha for name, sha in protocol['implementation_sha256'].items())
                or contract['model_artifacts'] != protocol['model_hashes']
                or contract['source_sha256'] != protocol['implementation_sha256']['llama_locked_replication.py']
                or contract['settings'] != protocol['settings'] or contract['k_values'] != protocol['k_values']
                or contract['calibration_sha256'] != digest(calibration_path)
                or reader_contract['reader_source_sha256'] != protocol['implementation_sha256']['level5_locked_readout.py']
                or any(prior.get(key) != value for key, value in reader_contract.items())):
            raise ValueError('Llama reader provenance differs from the signed same-panel transfer')
        support_verified = llama_support_crosscheck(root, calibration, llama_protocol)
        if set(question_ids) & set(support_verified['question_ids']):
            raise ValueError('Llama support and locked questions overlap')
        provenance |= {'readout_contract_sha256': digest(readout / 'contract.json'),
                       'parent_protocol_sha256': digest(PARENT_PROTOCOL), 'locked_manifest_sha256': digest(LOCKED_MANIFEST),
                       'support_archive_summary_sha256': support_verified['support_archive_summary_sha256'],
                       'support_archive_contract_sha256': support_verified['support_archive_contract_sha256'],
                       'model_artifacts': contract['model_artifacts'],
                       'support_test_question_ids_disjoint': True}
    bank = verified_arm_bank(native_root, 20)
    if len(question_ids) != len(bank) or len(set(question_ids)) != len(bank):
        raise ValueError('Locked prompt and ballot bank question counts disagree')
    scores, flat = [], []
    for q, group in enumerate(bank):
        path = readout / 'receipts' / f'{q:04}.json'
        if digest(path) != prior['confidence_receipt_sha256'][path.name]:
            raise ValueError(f'Frozen readout receipt hash mismatch at {path}')
        read = read_json(path)
        feature_rows = read['rows']
        if (read['question_id'] != question_ids[q] or len(feature_rows) != len(group)
                or [(r['q'], r['slot'], r['tokens']) for r in feature_rows] != [(r['q'], r['slot'], r['tokens']) for r in group]):
            raise ValueError(f'Frozen readout receipt coordinate mismatch at {path}')
        scores.append([row | {'negative_length': -row['tokens']} for row in feature_rows])
        flat.extend((row['q'], row['slot'], row['pre_boxed_self_certainty']) for row in feature_rows)
    if sum(value is None for _, _, value in flat) != prior['pre_boxed_missing']:
        raise ValueError('Frozen preboxed missing count differs from confidence receipts')
    readers = (*MATH_READERS, 'negative_length')
    cisc = (frozen_cisc(root / 'cisc', native_root, native, bank, question_ids)
            if llama_protocol is None else {'status': 'OUT_OF_SCOPE'})
    if cisc['status'] == 'COMPLETE':
        readers += ('cisc_p_true',)
        scores = [[a | b for a, b in zip(left, right)] for left, right in zip(scores, cisc.pop('scores'))]
    policies = replay_bank(bank, flat, calibration, k_values=(4, 20))
    k4_identity = cross_batch_audit(native_root, bank, k_values=(4, 20))['k4']
    for key in ('token_or_seed_mismatch_coordinates','normalized_answer_mismatch_coordinates'):
        k4_identity[key] = [list(coordinates) for coordinates in k4_identity[key]]
    if k4_identity != prior['cross_batch_native_vs_k20_prefix']['k4']:
        raise ValueError('Native K4-versus-prefix token or answer differences did not reproduce')
    audit_by_k = {}
    for k in (4, 20):
        translated = {}
        for name, result in policies[f'k{k}'].items():
            if not isinstance(result, dict):
                continue
            prior_policy = prior['readout_curve'][f'k{k}'][name]
            if any(result[key] != prior_policy[key] for key in ('winner', 'winner_correct', 'exact_flips', 'certified_prefix_calls')):
                raise ValueError(f'MATH K{k} winner or certificate does not reproduce archive')
            translated[name] = {'wins': result['winner_correct'], 'winner': result['winner']}
        weighted = {'pre_boxed_self_certainty': translated['normalized_certainty']}
        if k == 20 and cisc['status'] == 'COMPLETE':
            weighted['cisc_p_true'] = cisc['policy']
        collated = audit([r[:k] for r in bank], [r[:k] for r in scores], readers,
                         weighted, translated['normalized_uniform'])
        changes = [row for row in collated['questions'] if row['policies'][CERTAINTY]['changed']]
        collated['changed_answers'] = [{**row, 'source_row_id': question_ids[row['q']],
                                       'prefix_tickets': [{'answer': b['answer'], 'correct': b['correct'], 'slot': b['slot'],
                                                           CERTAINTY: score[CERTAINTY]}
                                                          for b, score in zip(bank[row['q']][:k], scores[row['q']][:k])]}
                                      for row in changes]
        collated['changed_correctness_summary'] = winner_change_summary(changes, CERTAINTY)
        collated['vote_replay'] = {name: {key: v[key] for key in ('score_pct', 'coverage_pct', 'mean_certified_calls',
                                                                 'exact_flips', 'bank_tokens', 'replay_tokens')}
                                   for name, v in policies[f'k{k}'].items() if isinstance(v, dict)}
        audit_by_k[f'k{k}'] = collated
    audit_by_k['k4']['native_k4_vs_k20_prefix'] = k4_identity
    return {'results': audit_by_k, 'cross_slots_k20': cross_slots(bank, scores, readers),
            'cisc': cisc, 'question_source_ids': question_ids,
            'reader_missing': {'pre_boxed_tickets': prior['pre_boxed_missing'], 'total_tickets': len(flat),
                               'native_text_decode_exact_mismatch': prior['native_text_decode_exact_mismatch']},
            'provenance': {'native_summary_sha256': digest(native_root / 'summary.json'),
                           'k20_summary_sha256': native['arm_summary_sha256']['20'],
                           'readout_summary_sha256': digest(readout / 'summary.json'),
                           'support_calibration_sha256': digest(calibration_path),
                           'support_calibration': calibration, 'support_crosscheck': support_verified,
                           'no_reader_refit': True, **provenance}}


def countdown_audit(source, compact_path):
    compact = read_json(compact_path)
    contract = read_json(source / 'contract.json')
    frozen = read_json(source / 'probes_frozen.json')
    archive = read_json(source / 'spectral_summary.json')
    if (compact['status'] != 'COMPLETE' or compact['contract_sha256'] != digest(source / 'contract.json')
            or compact['frozen_readers_sha256'] != digest(source / 'probes_frozen.json')
            or compact['spectral_summary_sha256'] != digest(source / 'spectral_summary.json')
            or any(checksum != digest(source / f'probe_{name}.npz') for name, checksum in compact['reader_state_sha256'].items())
            or (contract['generation']['task'], contract['test_draws']) != ('countdown', 50)):
        raise ValueError('Compact score export does not match the frozen K50 capture and readers')
    rows = compact['rows']
    if [(r['member'], r['q']) for r in rows] != [(member, q) for member in range(50) for q in range(256)]:
        raise ValueError('Incomplete or unordered 50×256 frozen Countdown bank')
    readers = ('self_certainty', 'mean_logprob', 'negative_length', 'length_logprob', 'hidden')
    score_rows = [row | {'negative_length': -row['tokens']} for row in rows]
    answers = np.asarray([r['answer'] for r in rows], dtype=object).reshape(50, 256)
    correct = np.asarray([r['correct'] for r in rows], dtype=bool).reshape(50, 256)
    original = archive['test_arms']['50']
    confidence = frozen['simple_confidence']
    chosen = {'self_certainty': 'simple_confidence', 'length_logprob': 'length_logprob', 'hidden': 'hidden'}
    policies = {}
    for name, arm in {'uniform': 'uniform', **chosen}.items():
        beta = original[arm]['policy_beta']
        values = np.zeros(answers.shape) if name == 'uniform' else np.asarray([r[name] for r in rows]).reshape(answers.shape)
        if name == 'self_certainty':
            values = (values - confidence['mean']) / confidence['scale']
        outcome = grouped_vote(answers, correct, values, beta=beta)
        if (outcome['winner'].tolist() != original[arm]['winner'] or outcome['wins'].tolist() != original[arm]['wins']
                or outcome['coverage'].tolist() != original[arm]['coverage'] or outcome['flips'] != original[arm]['zero_flips']):
            raise ValueError(f'Recovered frozen scores do not reproduce archived winners and certificates for {arm}')
        policies[name] = {'winner': outcome['winner'].tolist(), 'wins': outcome['wins'].tolist()}
    bank = [[rows[q + 256 * member] for member in range(50)] for q in range(256)]
    scores = [[score_rows[q + 256 * member] for member in range(50)] for q in range(256)]
    result = audit(bank, scores, readers, {name: policies[name] for name in chosen}, policies['uniform'])
    return {'result': result, 'cross_slots_k50': cross_slots(bank, scores, readers), 'provenance': {
        'score_export_sha256': digest(compact_path), 'contract_sha256': digest(source / 'contract.json'),
        'frozen_readers_sha256': digest(source / 'probes_frozen.json'),
        'spectral_summary_sha256': digest(source / 'spectral_summary.json'),
        'support_calibration_verified': compact['support_calibration_verified'],
        'self_certainty_vote_policy': confidence, 'selected_frozen_probes': frozen['selected'],
        'score_exporter_sha256': compact['export_source_sha256'], 'no_reader_refit': True,
    }}


def markdown(result):
    math = result['math']['results']['k20']
    countdown = result['countdown']['result']
    math_models = {'Qwen MATH': result['math']}
    if 'math_llama' in result:
        math_models['Llama MATH'] = result['math_llama']
    panels = {f'{name} K20': (model['results']['k20'], CERTAINTY, 'pre_boxed_mean_logprob')
              for name, model in math_models.items()}
    panels['Countdown K50'] = (countdown, 'self_certainty', 'mean_logprob')
    lines = ['# 固定票箱的分层置信度审计', '',
             '在 256 道冻结题上按原始正确标签和均匀投票结果分层。AUROC 先在每道混合题内计算，再按题平均。'
             '区间按题重抽样。全部正确或全部错误题缺少一个类别，AUROC 未定义。'
             '两种任务的 certainty 采集范围不同，MATH 用首个 boxed 前，Countdown 用完整生成。'
             '两种 MATH 模型共用锁定题，各自生成票箱。', '',
             '| 票箱 | 分层 | 题数 | AUROC 可用题 | certainty AUROC [95% CI] | logprob AUROC [95% CI] | certainty 分差 | 救回/丢失 |',
             '|---|---|---:|---:|---:|---:|---:|---:|']

    def auc_cell(cell):
        return ('—' if cell['macro_auc'] is None else
                f"{cell['macro_auc']:.3f} [{cell['question_bootstrap_95'][0]:.3f}, {cell['question_bootstrap_95'][1]:.3f}]")

    for label, (panel, score, logprob) in panels.items():
        for group in (*STRATA, 'all_mixed', 'mixed_agg_loss/correct_wrong_gap_le2'):
            info = panel['groups'][group]
            certainty = info['readers'][score]
            change = info['policy_deltas'][score]
            gap = certainty['correct_minus_top_wrong_mean']['mean']
            gap_text = '—' if gap is None else f'{gap:+.3f}'
            lines.append(f"| {label} | {group} | {info['questions']} | {certainty['auc_observed']['questions']} | "
                         f"{auc_cell(certainty['auc_observed'])} | "
                         f"{auc_cell(info['readers'][logprob]['auc_observed'])} | {gap_text} | {change['rescues']}/{change['lost']} |")
    lines += ['', '主表分差为同题正确票的平均 certainty 减去最高频有效错误答案簇的平均 certainty。同频错误簇按先出现者取值。'
              '近并列按最高票正确组与最高票错误组之差的绝对值 ≤2。JSON 同时给出全局前两组的票差、'
              '并列最高频错误簇的其他处理方式、缺分数和仅有效答案的 AUROC。', '',
              '### 分层和评分使用不同票', '',
              '| 票箱 | 另一半票划为 MV-win | 另一半票划为 Agg-Loss |',
              '|---|---:|---:|']
    split_models = [(f'{name} K20', CERTAINTY, model['cross_slots_k20']) for name, model in math_models.items()]
    split_models.append(('Countdown K50', 'self_certainty', result['countdown']['cross_slots_k50']))
    for label, key, values in split_models:
        cells = [values['combined'][group][key] for group in STRATA[2:]]
        lines.append(f"| {label} | {auc_cell(cells[0])}，n={cells[0]['questions']} | {auc_cell(cells[1])}，n={cells[1]['questions']} |")
    lines += ['', '奇偶分票各做一次，两个半组都要包含正确票和错票。同一题在同一分层的两个方向先平均，再做题级 bootstrap。'
              '这项检查仍使用同一组题和既有票，分层结果用于描述不同题型上的信号。']
    if 'math_llama' in result:
        disjoint = result['math_llama']['cross_slots_k20']['combined']['mixed_agg_loss'][CERTAINTY]
        whole = result['math_llama']['results']['k20']['groups']['mixed_agg_loss']['readers'][CERTAINTY]['auc_observed']
        lines.append(f"Llama 的全票箱失败层为 {auc_cell(whole)}（n={whole['questions']}），"
                     f"分票失败层为 {auc_cell(disjoint)}（n={disjoint['questions']}）。"
                     '分票后的题集有变化，区间也高于 0.5，说明失败层的判别信号依赖分层口径。')
    lines += ['', '### 票权实际改变了什么', '']
    for name, model in math_models.items():
        missing = model['reader_missing']
        lines.append(f"- {name} K20 有 {missing['pre_boxed_tickets']}/{missing['total_tickets']} 票缺少首个 boxed 前的置信度。"
                     '固定投票保留中性权重，AUROC 只用有分数的票。')
        for k in (4, 20):
            panel = model['results'][f'k{k}']
            value = panel['groups']['all']['policy_deltas'][CERTAINTY]
            ties = panel['changed_correctness_summary']
            replay = panel['vote_replay']
            uniform, weighted = (replay[label] for label in ('normalized_uniform', 'normalized_certainty'))
            interval = value['delta_pp']['question_bootstrap_95']
            n = value['delta_pp']['questions']
            lines.append(f"- {name} K{k}，{uniform['score_pct']:.2f}% → {weighted['score_pct']:.2f}%，"
                         f"救回 {value['rescues']} 题，丢失 {value['lost']} 题，净变 {value['delta_pp']['mean']:+.2f} pp，"
                         f"配对 95% bootstrap 区间 [{interval[0]:+.2f}, {interval[1]:+.2f}] pp，"
                         f"配对精确检验 p={value['exact_two_sided_sign_p']:.4f}。"
                         f"{ties['within_tied_original_leaders']}/{ties['changed_answers']} 个赢家变化发生在原先并列第一的答案之间。"
                         f"相对完整投票，均匀翻转 {uniform['exact_flips']}/{n}，加权翻转 {weighted['exact_flips']}/{n}。")
        native_k4 = model['results']['k4']['native_k4_vs_k20_prefix']
        lines.append(f"- {name} 这里的 K4 使用 K20 票箱前四票，与独立原生 K4 有 "
                     f"{native_k4['normalized_answer_mismatch_tickets']}/{native_k4['audited_tickets']} 个规范化答案不一致。")
    for name, value in countdown['groups']['all']['policy_deltas'].items():
        lines.append(f"- Countdown K50 {name} 救回 {value['rescues']} 题，丢失 {value['lost']} 题，"
                     f"净变化 {value['delta_pp']['mean']:+.2f} pp。")
    cisc = result['math']['cisc']
    if cisc['status'] == 'COMPLETE':
        v = math['groups']['all']['policy_deltas']['cisc_p_true']
        lines.append(f"- 同票箱规范化 CISC 救回 {v['rescues']} 题，丢失 {v['lost']} 题，"
                     f"净变化 {v['delta_pp']['mean']:+.2f} pp。")
    else:
        lines.append(f"- CISC 逐题收据待齐备。生成本报告时已同步 {cisc['receipts_on_disk']}/256 份。")
    if 'math_llama' in result:
        calibration = result['math_llama']['provenance']['support_crosscheck']
        lines.append(f"- Llama 校准来自自身独立的 {calibration['verified_ballots']} 票无标签支持，也已重新核验原票、"
                     f"{calibration['finite']} 个有效分数和总体标准差。")
    lines += ['', '全部 Countdown 投票和 MATH 的支持集校准正权重投票已从原票逐题复算。'
              '本分析无模型调用，保留的历史票箱未重采样。', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--math', type=Path, default=MATH)
    parser.add_argument('--math-calibration', type=Path, default=CALIBRATION)
    parser.add_argument('--math-support', type=Path, default=SPRINT / 'a6000/math_l5_support')
    parser.add_argument('--llama', type=Path, default=LLAMA)
    parser.add_argument('--llama-protocol', type=Path, default=LLAMA_PROTOCOL)
    parser.add_argument('--countdown', type=Path, default=COUNTDOWN)
    parser.add_argument('--countdown-scores', type=Path, default=SPRINT / 'countdown_k50_stratified_scores.json')
    parser.add_argument('--out', type=Path, default=SPRINT / 'stratified_readout_audit.json')
    parser.add_argument('--markdown', type=Path)
    args = parser.parse_args()
    result = {'method': {'scores': 'Frozen per-ballot observations. AUROC averages within-question correct vs incorrect ranking with half-credit ties.',
                         'bootstrap': '6,000 percentile bootstrap draws of question-level values; descriptive, no selection correction.',
                         'strata': 'All-correct/all-wrong by raw labels; mixed groups by chronological uniform winner; abstentions are wrong ballots.',
                         'missing': 'AUROC excludes missing scores, also reports common-ticket and valid-answer-only versions.',
                         'gap': 'Mean observed score of all correct ballots minus mean score of the most frequent valid wrong answer. Chronological priority breaks tied wrong clusters.',
                         'margin': 'Top-two uniform count gap and a separate best-correct versus best-wrong count gap. Defined near ties have absolute gap ≤2.',
                         'gap_sensitivity': 'Also gives pooled tied wrong groups, higher mean confidence among equally popular wrong groups, and all wrong ballots.',
                         'scope': 'Same archived tickets and frozen judges. Stratum contrasts are descriptive and outcome-conditioned.'}}
    result['math'] = math_audit(args.math, args.math_calibration, args.math_support)
    if (args.llama / 'readout/summary.json').is_file():
        result['math_llama'] = math_audit(args.llama, args.llama / 'support_calibration.json', None,
                                          llama_protocol=args.llama_protocol)
        if result['math_llama']['question_source_ids'] != result['math']['question_source_ids']:
            raise ValueError('Qwen and Llama do not share the same ordered panel')
    result['countdown'] = countdown_audit(args.countdown, args.countdown_scores)
    atomic_json(args.out, result)
    (args.markdown or args.out.with_suffix('.md')).write_text(markdown(result))


if __name__ == '__main__':
    main()
