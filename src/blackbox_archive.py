#!/usr/bin/env python3
"""Reconstruct complete ballot matrices and measure black-box Countdown behavior."""

import argparse
import ast
from collections import Counter
from itertools import combinations
from pathlib import Path
import math
import re

import numpy as np

from formal_discovery import atomic_json, digest, read_json
from formal_serving import weighted_winner

ARM_NAMES = (
    'base_k10_batched', 'base_k50_batched', 'top10_uniform_exact',
    'tandem10_uniform_exact', 'tandem10_softmax_exact', 'random_pool_top10_exact',
)
WRONG_CATEGORIES = ('cap_hit', 'no_completed_answer_tag', 'answer_tag_vote_rejected', 'legal_formula_wrong_target')
ANSWER_TAG = re.compile(r'<answer>(.*?)</answer>', re.DOTALL)
THINK_TAG = re.compile(r'<think>(.*?)</think>', re.DOTALL)
FIRST_MOVE = re.compile(r'(?<![\w.])([0-9]+)\s*([+\-−*×/÷])\s*([0-9]+)\s*=')
OPERATOR = str.maketrans({'−': '-', '×': '*', '÷': '/'})
HANDLER = (Path(__file__).resolve().parents[2] / 'handoff_pkg/thrift-anchor-handoff/third_party/NeuralThickets'
           / 'data_handlers/countdown.py')


def ballot_matrix(receipt, question_count):
    rows = receipt['decoded_rows'] + receipt['vote_identity']['audit_rows']
    keyed = {(row['member'], row['q']): row for row in rows}
    k = receipt['k']
    expected = {(member, q) for member in range(k) for q in range(question_count)}
    if len(keyed) != len(rows) or set(keyed) != expected:
        raise ValueError(f'Incomplete or duplicate full ballots for {receipt.get("arm", "arm")}')
    return [[keyed[member, q] for q in range(question_count)] for member in range(k)]


def ballot_category(row, cap):
    """Archived reward residues identify closing tags under the frozen Countdown judge."""
    if row['correct']:
        return 'correct'
    if row['tokens'] == cap:
        return 'cap_hit'
    if row['answer']:
        return 'legal_formula_wrong_target'
    if np.isclose(row['reward'], (0., .01)).any():
        return 'no_completed_answer_tag'
    if np.isclose(row['reward'], (.05, .06, .1)).any():
        return 'answer_tag_vote_rejected'
    raise ValueError(f'Unexpected reward for a wrong Countdown ballot: {row}')


def distribution(values):
    x = np.asarray(values, dtype=float)
    if len(x) == 0:
        return {'n': 0, 'mean': None, 'p10': None, 'p50': None, 'p90': None}
    a, b, c = np.percentile(x, [10, 50, 90])
    return {'n': len(x), 'mean': float(x.mean()), 'p10': float(a), 'p50': float(b), 'p90': float(c)}


def choose2(n):
    return n * (n - 1) // 2


def entropy(labels):
    return -sum((n / len(labels)) * math.log2(n / len(labels)) for n in Counter(labels).values())


def vote_observables(ballots, cap, winner):
    categories = Counter(ballot_category(row, cap) for member in ballots for row in member)
    k = len(ballots)
    n = len(ballots[0])
    total = k * n
    wrong = total - categories['correct']
    agreement_numerator = agreement_denominator = 0
    true_votes = []
    coverage, accuracy = [], []
    entropy_all, entropy_valid, top_wrong_mass, valid_count = [], [], [], []
    for rows in zip(*ballots):
        labels = [row['answer'] or '' for row in rows]
        valid = [answer for answer in labels if answer]
        wrong_valid = [row['answer'] for row in rows if row['answer'] and not row['correct']]
        selected = winner(dict(enumerate(labels)))
        hits = sum(row['correct'] for row in rows)
        true_votes.append(hits)
        coverage.append(hits > 0)
        accuracy.append(bool(selected) and any(row['correct'] and row['answer'] == selected for row in rows))
        entropy_all.append(entropy(labels))
        valid_count.append(len(valid))
        if valid:
            entropy_valid.append(entropy(valid))
        wrong_groups = Counter(wrong_valid)
        top_wrong_mass.append(max(wrong_groups.values(), default=0) / k)
        agreement_denominator += choose2(len(wrong_valid))
        agreement_numerator += sum(choose2(n) for n in wrong_groups.values())
    ncorrect = sum(accuracy)
    ncovered = sum(coverage)
    lengths = [row['tokens'] for rows in ballots for row in rows]
    return {'votes': total, 'wrong_ballots': wrong, 'questions': n, 'k': k,
            'coverage_pct': 100 * ncovered / n, 'accuracy_pct': 100 * ncorrect / n,
            'aggregation_loss_pp': 100 * (ncovered - ncorrect) / n,
            'wrong_categories': {name: {'count': categories[name], 'share_of_all_pct': 100 * categories[name] / total,
                                        'share_of_wrong_pct': 100 * categories[name] / wrong if wrong else None}
                                 for name in WRONG_CATEGORIES},
            'wrong_cap_hits_with_empty_vote': sum(not row['correct'] and row['tokens'] == cap and not row['answer']
                                                  for member in ballots for row in member),
            'invalid_abstention_pct': 100 * sum(not row['answer'] for member in ballots for row in member) / total,
            'all_cap_hits': lengths.count(cap), 'output_tokens': distribution(lengths),
            'answer_entropy_all_mean_bits': float(np.mean(entropy_all)),
            'answer_entropy_valid_only_bits': distribution(entropy_valid),
            'wrong_valid_pair_answer_agreement': (agreement_numerator / agreement_denominator
                                                 if agreement_denominator else None),
            'wrong_valid_pairs': agreement_denominator, 'same_answer_wrong_valid_pairs': agreement_numerator,
            'mean_top_wrong_votes_fraction': float(np.mean(top_wrong_mass)),
            'per_question': {'correct_ballot_count': true_votes, 'winner_correct': accuracy,
                             'answer_entropy_all_bits': entropy_all, 'valid_vote_count': valid_count,
                             'top_wrong_votes_fraction': top_wrong_mass}}


def pairwise_error(correct):
    """Keep co-failure and Pearson correlation distinct, omitting constant rows from the latter."""
    errors = 1. - np.asarray(correct, dtype=float)
    n = errors.shape[-1]
    rows, cols = np.triu_indices(errors.shape[-2], 1)
    joint_matrix = np.einsum('...iq,...jq->...ij', errors, errors)
    joint = joint_matrix[..., rows, cols] / n
    margin = errors.mean(axis=-1)
    cov = joint - margin[..., rows] * margin[..., cols]
    scales = np.sqrt(margin * (1 - margin))
    denominator = scales[..., rows] * scales[..., cols]
    defined = denominator > 0
    correlations = np.divide(cov, denominator, where=defined, out=np.zeros_like(cov))
    valid_pairs = defined.sum(axis=-1)
    avg = np.divide(correlations.sum(axis=-1), valid_pairs, where=valid_pairs > 0,
                    out=np.full(np.shape(valid_pairs), np.nan))
    if errors.ndim == 3:
        return joint.mean(axis=-1), avg
    return {'mean_error_rate': float(margin.mean()), 'mean_joint_error': float(joint.mean()),
            'mean_error_pearson': float(avg) if valid_pairs else None,
            'pearson_pairs_defined': int(valid_pairs), 'member_pairs': len(rows)}


def paired_error_contrast(reference, challenger, reps=3000):
    if reference.shape[1] != challenger.shape[1]:
        raise ValueError('Paired contrast needs the identical question panel')
    n = reference.shape[1]
    indices = np.random.default_rng(2861).integers(n, size=(reps, n))
    results = []
    for correctness in (reference, challenger):
        results.append(pairwise_error(correctness[:, indices].transpose(1, 0, 2)))
    intervals = []
    for old, new in zip(*results):
        diffs = (new - old)[np.isfinite(new - old)]
        intervals.append(np.quantile(diffs, [.025, .975]).tolist() if len(diffs) else [None, None])
    return {'joint_error_delta_95': intervals[0], 'pearson_delta_95': intervals[1], 'paired_question_bootstrap': reps}


def group_svd(errors, roster, global_right):
    selected = errors[roster]
    norm = np.sum(selected ** 2)
    energy = float(np.sum(np.einsum('ij,j->i', selected, global_right) ** 2) / norm) if norm else None
    return {'pc1_projection_fraction': energy, 'residual_fraction': 1 - energy if energy is not None else None}


def stage_geometry(pool, rosters, repetitions=3000):
    correct = np.asarray([candidate['correct'] for candidate in pool], dtype=bool)
    error = (~correct).astype(float)
    centered = error - error.mean(axis=0)
    axes = {}
    for name, x in (('raw_error', error), ('column_centered_error', centered)):
        _, s, v = np.linalg.svd(x, full_matrices=False)
        energy = s ** 2
        axes[name] = {'global_pc1_evr': float(energy[0] / energy.sum()), 'singular_values': s.tolist(),
                      'first_right_vector': v[0].tolist(),
                      'groups': {group: group_svd(x, roster, v[0]) for group, roster in rosters.items()}}
    observed = {name: pairwise_error(correct[roster]) for name, roster in rosters.items()}
    rng = np.random.default_rng(2861)
    random_rosters = np.asarray([rng.choice(len(correct), 10, replace=False) for _ in range(repetitions)])
    random_joint, random_pearson = pairwise_error(correct[random_rosters])
    random_diagnostics = {'joint_error': distribution(random_joint),
                          'pearson': distribution(random_pearson[np.isfinite(random_pearson)]),
                          'mean_error_rate': distribution(1 - correct[random_rosters].mean(axis=(1, 2)))}
    for name, axis in axes.items():
        x = error if name == 'raw_error' else centered
        random_norm = np.sum(x[random_rosters] ** 2, axis=(1, 2))
        per_roster_energy = np.sum(np.einsum('ij,j->i', x, axis['first_right_vector'])[random_rosters] ** 2, axis=1)
        axis['random10_pc1_projection_fraction'] = distribution(per_roster_energy[random_norm > 0] /
                                                              random_norm[random_norm > 0])
    return {'shape': list(correct.shape), 'axes': axes, 'rosters': {name: x.tolist() for name, x in rosters.items()},
            'groups': observed, 'random10_within_pool': random_diagnostics, 'random_draws': repetitions,
            'random_roster_definition': 'Uniformly sample 10 distinct Stage-3 survivors. Support only.',
            'paired_top_to_tandem': paired_error_contrast(correct[rosters['top10']], correct[rosters['tandem10']])}


def novel_rescue(base_hit, method_hit, method_winner, source_ids):
    base_hit = np.asarray(base_hit, dtype=bool)
    method_hit, method_winner = (np.asarray(x, dtype=bool) for x in (method_hit, method_winner))
    if not (len(base_hit) == len(method_hit) == len(method_winner) == len(source_ids)) or np.any(method_winner & ~method_hit):
        raise ValueError('Novel Rescue requires aligned questions and a full method ballot panel')
    missed = ~base_hit
    winner_rows = np.flatnonzero(missed & method_winner)
    n = int(missed.sum())
    return {'base_zero_hit_questions': n, 'any_ballot_rescues': int((missed & method_hit).sum()),
            'winner_rescues': len(winner_rows), 'winner_rescue_pct': 100 * len(winner_rows) / n if n else None,
            'winner_rescue_qids': winner_rows.tolist(), 'winner_rescue_source_ids': [source_ids[q] for q in winner_rows],
            'missed_by_method_among_base_hit': int((base_hit & ~method_hit).sum())}


def first_fork(first, second):
    """Return the common prefix length and whether the next two observed tokens differ."""
    for i, (a, b) in enumerate(zip(first, second)):
        if a != b:
            return i, True
    return min(len(first), len(second)), False


def raw_error_category(row, item):
    """Use the frozen judge's formats and number multiset without evaluating response code."""
    if row['correct']:
        return 'correct'
    if row['finish_reason'] == 'length':
        return 'length_stopped'
    if row['answer']:
        return 'legal_formula_wrong_target'
    matches = ANSWER_TAG.findall(row['text'])
    if not matches:
        return 'missing_completed_answer_tag'
    formula = matches[-1].strip()
    if not re.fullmatch(r'[0-9+\-*/() ]+', formula):
        return 'empty_or_disallowed_answer_format'
    try:
        ast.parse(formula, mode='eval')
    except SyntaxError:
        return 'malformed_formula'
    if sorted(map(int, re.findall(r'\d+', formula))) != sorted(item['numbers']):
        return 'illegal_number_multiset'
    return 'formula_eval_failure_or_other_rejection'


def repeated_tail(row, width=16, repetitions=3):
    """Flag three repeats of any 1–16 token motif at a length-stopped tail."""
    if row['finish_reason'] != 'length':
        return False
    ids = row['token_ids']
    return any(len(ids) >= size * repetitions and ids[-size * repetitions:] == ids[-size:] * repetitions
               for size in range(1, width + 1))


def first_move(match):
    a, operation, b = match.groups()
    symbol = operation.translate(OPERATOR)
    a, b = int(a), int(b)
    if symbol in ('*', '+') and b < a:
        a, b = b, a
    return a, symbol, b


def raw_trace_diagnostics(ballots, items, token_spans=None):
    fields = {'text', 'token_ids', 'finish_reason'}
    if not all(fields <= row.keys() for rows in ballots for row in rows):
        return {'status': 'UNAVAILABLE', 'reason': 'Archive lacks continuation text, token IDs and stop reason.'}
    if not all(len(rows) == len(items) for rows in ballots):
        raise ValueError('Raw traces must align with each question item')
    categories = Counter(raw_error_category(row, item) for rows in ballots for row, item in zip(rows, items))
    body_chars, body_tokens, pair_forks, relative_forks = [], [], [], []
    no_observed_mismatch = answer_mismatch_early = 0
    pair_fork_means, first_mismatch_by_q = [], []
    different_answer_forks, arithmetic_move_by_q = [], []
    tail_repetitions = 0
    for rows in zip(*ballots):
        question_forks = []
        question_moves = []
        for row in rows:
            if len(row['token_ids']) != row['tokens']:
                raise ValueError('Stored token IDs and decode length disagree')
            tail_repetitions += repeated_tail(row)
            match = THINK_TAG.search(row['text'])
            if match:
                body_chars.append(len(match.group(1)))
                if token_spans is not None:
                    observed = token_spans.think_span(row, match.span(1))
                    if observed is not None:
                        body_tokens.append(observed)
            before_answer = row['text'].split('<answer>', 1)[0].removeprefix('<think>')
            move = FIRST_MOVE.search(before_answer)
            question_moves.append(first_move(move) if move else None)
        moves = [move for move in question_moves if move is not None]
        differing_moves = sum(a != b for a, b in combinations(moves, 2))
        arithmetic_move_by_q.append({'both_observed': choose2(len(moves)), 'different_move': differing_moves})
        for left, right in combinations(rows, 2):
            short = min(left['tokens'], right['tokens'])
            fork, diverged = first_fork(left['token_ids'], right['token_ids'])
            if diverged:
                pair_forks.append(fork)
                question_forks.append(fork)
                relative_forks.append(fork / short)
                if left['answer'] != right['answer']:
                    different_answer_forks.append(fork)
                    answer_mismatch_early += fork < 32
            else:
                no_observed_mismatch += 1
        pair_fork_means.append(float(np.mean(question_forks)) if question_forks else None)
        first_mismatch_by_q.append(len(question_forks))
    observed_move_pairs = sum(row['both_observed'] for row in arithmetic_move_by_q)
    different_move_pairs = sum(row['different_move'] for row in arithmetic_move_by_q)
    return {'status': 'COMPLETE', 'raw_error_categories': dict(categories),
            'closed_think_body_chars': distribution(body_chars),
            'closed_think_body_observed_tokens': distribution(body_tokens),
            'length_stopped_with_periodic_tail': tail_repetitions,
            'periodic_tail_definition': 'Exact 1–16-token motif repeated at least three times at end. Descriptive proxy.',
            'generated_pair_first_differing_token_zero_based': distribution(pair_forks),
            'first_differing_token_conditional_on_distinct_normalized_answers': distribution(different_answer_forks),
            'first_arithmetic_move_proxy': {'pairs_with_both_moves': observed_move_pairs,
                'different_moves': different_move_pairs,
                'different_move_pct': 100 * different_move_pairs / observed_move_pairs if observed_move_pairs else None,
                'by_question': arithmetic_move_by_q},
            'relative_to_shorter_continuation': distribution(relative_forks),
            'identical_or_prefix_censored_pairs': no_observed_mismatch,
            'under32_token_and_final_answer_differs': answer_mismatch_early,
            'total_pairs': len(pair_forks) + no_observed_mismatch,
            'by_question_mean_first_differing_token': pair_fork_means,
            'by_question_pairs_with_observed_divergence': first_mismatch_by_q,
            'interpretation': 'An early token mismatch can reflect wording alone. Wrong target after legal number use can reflect search or arithmetic.'}


def arm_observables(path, items, cap):
    receipt = read_json(path)
    ballots = ballot_matrix(receipt, len(items))
    weights, priority = receipt['weight_mass'], receipt['fixed_tie_priority']
    result = vote_observables(ballots, cap, lambda labels: weighted_winner(labels, weights, priority))
    reported = receipt['questions']
    computed = result['per_question']
    if (computed['winner_correct'] != [row['correct'] for row in reported]
            or [count > 0 for count in computed['correct_ballot_count']] != [row['full_answer_coverage'] for row in reported]):
        raise ValueError(f'Full ballot replay disagrees with the serving receipt {path}')
    correct = np.asarray([[row['correct'] for row in rows] for rows in ballots], dtype=bool)
    result.update({'voter_ids': receipt['voter_ids'], 'temperature': receipt['temperature'], 'sha256': digest(path),
                   'path': str(path), 'retained_ballot_keys': sorted({key for rows in ballots for row in rows for key in row}),
                   'locked_test_errors': pairwise_error(correct), 'raw_trace': raw_trace_diagnostics(ballots, items)})
    return result, correct


def run_archive(run):
    split = read_json(run / 'split.json')
    test_items = split['test']
    split_hash = digest(run / 'split.json')
    handler_hash = digest(HANDLER)
    cap = read_json(run / 'contract.json')['max_tokens']
    if handler_hash != read_json(run / 'contract.json')['handler_sha256']:
        raise ValueError('Historical reward inference requires the frozen Countdown handler')
    if split_hash != read_json(run / 'serving/settings.json')['split_sha256']:
        raise ValueError('Archived setting and split have different hashes')
    arms, matrices = {}, {}
    for name in ARM_NAMES:
        arms[name], matrices[name] = arm_observables(run / 'serving' / f'{name}.json', test_items, cap)
    base_hit = matrices['base_k50_batched'].any(axis=0)
    for name in ARM_NAMES:
        arms[name]['novel_rescue'] = novel_rescue(base_hit, matrices[name].any(axis=0),
                                                  arms[name]['per_question']['winner_correct'],
                                                  [item['source_row_id'] for item in test_items])
    discovery = run / 'discovery.json'
    pool = read_json(discovery)['primary']['candidates']
    index = {item['id']: i for i, item in enumerate(pool)}
    top, tandem = 'top10_uniform_exact', 'tandem10_uniform_exact'
    rosters = {tag: np.asarray([index[cid] for cid in arms[name]['voter_ids']])
               for tag, name in (('top10', top), ('tandem10', tandem))}
    calibration = {}
    for path in sorted((run / 'serving').glob('calibration_k*.json')):
        cell, _ = arm_observables(path, split['dev'], cap)
        calibration[path.stem] = {key: val for key, val in cell.items() if key != 'per_question'}
    stage_paths = sorted(run.glob('ballots/*/*.json'))
    stage_fields = Counter(tuple(sorted(row)) for path in stage_paths for row in read_json(path)['rows'])
    stage_schema = {'files': len(stage_paths), 'fields': [{'keys': list(keys), 'rows': count}
                                                        for keys, count in stage_fields.items()]}
    return {'run': str(run), 'discovery_ballot_schema': stage_schema, 'seed': read_json(run / 'contract.json')['seed'], 'split_sha256': split_hash,
            'discovery_sha256': digest(discovery), 'handler_sha256': handler_hash,
            'reward_implementation_sha256': digest(HANDLER.parents[1] / 'utils/reward_score/countdown.py'),
            'max_tokens': cap, 'arms': arms, 'base_dev_temperature_grid': calibration, 'stage3': stage_geometry(pool, rosters),
            'locked_test_top_to_tandem': paired_error_contrast(matrices[top], matrices[tandem])}


def added_arms(run, dual, wave):
    items = read_json(run / 'split.json')['test']
    base_path = run / 'serving/base_k50_batched.json'
    base_hit = np.asarray([[r['correct'] for r in rows] for rows in ballot_matrix(read_json(base_path), len(items))]).any(axis=0)
    results = {}
    for label, folder in (('dual_axis', dual), ('two_wave', wave)):
        if folder is None or not (folder / 'summary.json').exists():
            results[label] = {'status': 'PENDING'}
            continue
        contract = read_json(folder / 'contract.json')
        if label == 'dual_axis' and contract['split_sha256'] != digest(run / 'split.json'):
            raise ValueError('Different split for Dual Axis Novel Rescue')
        if label == 'two_wave' and (contract['split']['test'] != items or contract['evidence_kind'] != 'gpu_measurement'):
            raise ValueError('Different split or measurement type for Two Wave Novel Rescue')
        summary = read_json(folder / 'summary.json')
        parts = (folder / 'test', tuple(summary['selected'])) if label == 'dual_axis' else (
            folder / 'serving', ('static_tandem10_exact', 'adaptive_tandem10_exact'))
        arm_paths = {name: parts[0] / f'{name}.json' for name in parts[1]}
        results[label] = {'status': 'COMPLETE' if all(path.exists() for path in arm_paths.values()) else 'PARTIAL',
                          'archived_reference_sha256': digest(base_path), 'arms': {}}
        references = {'original_seed2861_base_k50': base_hit}
        if label == 'dual_axis' and (folder / 'test/base_k50_batched.json').exists():
            rerun = ballot_matrix(read_json(folder / 'test/base_k50_batched.json'), len(items))
            references['dual_axis_rerun_base_k50'] = [any(r['correct'] for r in rows) for rows in zip(*rerun)]
        for name, path in arm_paths.items():
            if path.exists():
                arm, matrix = arm_observables(path, items, 1024)
                results[label]['arms'][name] = {'accuracy_pct': arm['accuracy_pct'], 'sha256': digest(path),
                    'comparisons': {key: novel_rescue(reference, matrix.any(axis=0), arm['per_question']['winner_correct'],
                                                     [item['source_row_id'] for item in items])
                                    for key, reference in references.items()}}
    return results


def markdown(data):
    lines = ['# Countdown 黑盒机制审计', '', '所有服务臂均补齐省略票后复算。每行分母为该臂完整票数，'
             '额度为 1,024 生成 token。完整 JSON 保存了逐题结果、来源哈希与分组定义。', '',
             '| Seed | 票组 | 精度 % | 覆盖 % | 聚合损失 pp | 错误达额度 % | 额度内未闭合答案 % | 额度内有答案标签但拒绝 % | 额度内合法表达式未达目标 % | 错误答案同答率 % |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for run in data['runs']:
        for name, arm in run['arms'].items():
            categories = [arm['wrong_categories'][key]['share_of_all_pct'] for key in WRONG_CATEGORIES]
            vals = [arm['accuracy_pct'], arm['coverage_pct'], arm['aggregation_loss_pp'], *categories,
                    100 * arm['wrong_valid_pair_answer_agreement']]
            lines.append(f'| {run["seed"]} | `{name}` | ' + ' | '.join(f'{value:.2f}' for value in vals) + ' |')
    lines += ['', '有答案标签表示存在一对闭合标签，依据冻结 judge 的奖励值推得。达到额度与复读是两个不同观测。错的合法表达式可能是搜索失败，也可能是算术失误。'
              '两个历史归档都缺原始文本、继续 token IDs 和停止原因，无法恢复非法复用/遗漏、`<think>` 长度或首次分叉位置。', '',
              '锁定集 Base K=10 的温度为 1.0，Base K=50 为 0.3，权重专家为 0。该对比混合了温度、票数和权重来源。', '',
              '## Base 温度对照（64 道 dev 题）', '',
              '| Seed | K | 温度 | 错误达额度 % | 额度内有答案标签但拒绝 % | 错误答案同答率 % |',
              '|---|---:|---:|---:|---:|---:|']
    for run in data['runs']:
        for arm in run['base_dev_temperature_grid'].values():
            cap_hit, tagged_invalid = (arm['wrong_categories'][key]['share_of_all_pct']
                                       for key in ('cap_hit', 'answer_tag_vote_rejected'))
            agreement = 100 * arm['wrong_valid_pair_answer_agreement']
            lines.append(f'| {run["seed"]} | {arm["k"]} | {arm["temperature"]:.1f} | {cap_hit:.2f} | {tagged_invalid:.2f} | {agreement:.2f} |')
    lines += ['', '该表使用调温时已采集的 dev 票，仅作描述。', '',
              '## Stage 3 与锁定集', '',
              '| Seed | 原始/去列均值 PC1 EVR | PC1 投影占比 Top/Tandem/随机均值（原始） | 去均值投影占比 Top/Tandem/随机均值 | 支持集错误相关 Top/Tandem/随机均值 | 测试错误相关 Top/Tandem |',
              '|---|---|---|---|---|---|']
    for run in data['runs']:
        stage = run['stage3']; axes = stage['axes']; raw = axes['raw_error']; centered = axes['column_centered_error']
        proj = lambda a: [100 * a['groups'][k]['pc1_projection_fraction'] for k in ('top10', 'tandem10')] + [100 * a['random10_pc1_projection_fraction']['mean']]
        support = [stage['groups'][k]['mean_error_pearson'] for k in ('top10', 'tandem10')] + [stage['random10_within_pool']['pearson']['mean']]
        test = [run['arms'][k]['locked_test_errors']['mean_error_pearson'] for k in ('top10_uniform_exact', 'tandem10_uniform_exact')]
        vals = [' / '.join(f'{a:.3f}' for a in array) for array in
                ([100 * raw['global_pc1_evr'], 100 * centered['global_pc1_evr']], proj(raw), proj(centered), support, test)]
        lines.append(f'| {run["seed"]} | ' + ' | '.join(vals) + ' |')
    lines += ['', '投影占比为固定全池右奇异向量上的能量比例，剩余能量为正交残差。随机组为每种子 3,000 个均匀筛后随机队伍，仅有支持集数据。'
              '测试中的 `random_pool_top10_exact` 来自另一条等预算随机发现，具有不同定义。', '',
              '测试错误相关性差的区间使用锁定题上的配对自助法。', '']
    for run in data['runs']:
        top, tandem = (run['arms'][key]['locked_test_errors']['mean_error_pearson']
                       for key in ('top10_uniform_exact', 'tandem10_uniform_exact'))
        low, high = run['locked_test_top_to_tandem']['pearson_delta_95']
        lines.append(f'- Seed {run["seed"]} 的 Tandem 减 Top 为 {tandem - top:+.4f}，95% 区间 [{low:+.4f}, {high:+.4f}]。')
    lines += ['', '两个种子去列均值后 Tandem 在残余 PC1 上的投影都增加。', '',
              '## Base K=50 无正确票题目的新增攻克', '',
              '| Seed | 零命中题数 | Top-10 正确赢家/任一正确票 | Tandem-10 正确赢家/任一正确票 |',
              '|---|---:|---:|---:|']
    for run in data['runs']:
        a, b = (run['arms'][key]['novel_rescue'] for key in ('top10_uniform_exact', 'tandem10_uniform_exact'))
        lines.append(f'| {run["seed"]} | {a["base_zero_hit_questions"]} | {a["winner_rescues"]}/{a["any_ballot_rescues"]} '
                     f'| {b["winner_rescues"]}/{b["any_ballot_rescues"]} |')
    lines += ['', '零命中依赖冻结种子下实际抽取的 50 票。它衡量有限采样的互补性。', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, nargs='+', required=True)
    parser.add_argument('--dual-axis', type=Path)
    parser.add_argument('--two-wave', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    data = {'scope': 'Replayed full test ballots and descriptive Stage-3 support geometry. No new decoding or holdout tuning.',
            'bootstrap_scope': 'Paired question resampling within each archived seed and fixed roster.',
            'runs': [run_archive(run) for run in args.runs],
            'new_arms': added_arms(args.runs[0], args.dual_axis, args.two_wave)}
    atomic_json(args.out, data)
    args.out.with_suffix('.md').write_text(markdown(data))


if __name__ == '__main__':
    main()
