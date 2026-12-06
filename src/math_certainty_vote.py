#!/usr/bin/env python3
"""Replay bounded certainty-weighted voting on the historical MATH pilot."""

import argparse
from pathlib import Path

import numpy as np

from contrastive_spectral import grouped_vote
from formal_discovery import atomic_json, digest, read_json
from math_pilot_audit import bootstrap, read_archive


BETAS = (.125, .25, .5, 1.)
SCORE_CAP = 2.
MASS_SCALE = 1000


def loo_standardize(scores):
    """Use unlabeled scores from other questions for each calibration."""
    scores = np.asarray(scores, dtype=float)
    standardized = np.zeros_like(scores)
    calibration = []
    for q in range(scores.shape[1]):
        other = scores[:, np.arange(scores.shape[1]) != q]
        valid = other[np.isfinite(other)]
        center = float(valid.mean()) if len(valid) else 0.
        variance = float(np.square(valid - center).mean()) if len(valid) else 0.
        scale = max(np.sqrt(variance), 1e-6)
        available = np.isfinite(scores[:, q])
        standardized[available, q] = (scores[available, q] - center) / scale
        calibration.append({'center': center, 'scale': scale,
                            'other_questions': int(np.any(np.isfinite(other), axis=0).sum())})
    return standardized, calibration


def replay_weights(qids, answers, flags, scores, lengths, betas):
    outcomes = []
    baseline = None
    for beta in (0., *betas):
        rec = grouped_vote(answers, flags, scores, beta=beta, cap=SCORE_CAP, scale=MASS_SCALE)
        if rec['flips'] != 0:
            raise ArithmeticError(f'Exact certificate changed winner at beta {beta}')
        if baseline is None:
            baseline = rec['wins']
        differences = rec['wins'].astype(int) - baseline
        correct = [q for q, flag in zip(qids, rec['wins']) if flag]
        rescues = [q for q, change in zip(qids, differences) if change == 1]
        losses = [q for q, change in zip(qids, differences) if change == -1]
        outcomes.append({'beta': beta, 'accuracy_pct': float(100 * rec['wins'].mean()),
                         'coverage_pct': float(100 * rec['coverage'].mean()),
                         'aggregation_loss_pp': float(100 * np.mean(rec['coverage'] & ~rec['wins'])),
                         'accuracy_delta_pp': float(100 * differences.mean()),
                         'paired_question_bootstrap_95_pp': [100 * x for x in bootstrap(differences)],
                         'winner_correct_qids': correct, 'rescued_qids': rescues, 'lost_qids': losses,
                         'exact_flips': rec['flips'], 'mean_calls': float(rec['calls'].mean()),
                         'call_sum': int(rec['calls'].sum()), 'max_unseen_mass_per_ticket': rec['max_weight'],
                         'full_tokens': int(lengths.sum()), 'prefix_tokens': int(lengths[
                             np.arange(len(lengths))[:, None] < rec['calls']].sum()),
                         'by_question': {str(q): {'winner': answer, 'calls': int(calls), 'correct': bool(win)}
                                         for q, answer, calls, win in zip(qids, rec['winner'], rec['calls'], rec['wins'])}})
    return outcomes


def replay(source, manifest, audit_path):
    from math_pilot_data import grade, has_embedded_choices

    questions, ballots, _ = read_archive(source, manifest)
    qids = [q for q, item in enumerate(questions) if not has_embedded_choices(item['problem'])]
    rows = [row for row in ballots if row['q'] in qids]
    scores = np.asarray([r['outcomes']['2048']['pre_boxed_self_certainty'] for r in rows], dtype=float).reshape(-1, len(qids))
    lengths = np.asarray([r['outcomes']['2048']['tokens'] for r in rows], dtype=np.int64).reshape(scores.shape)
    labels = [grade(r['text'], questions[r['q']]) for r in rows]
    answers = np.asarray([r['normalized_key'] for r in labels], dtype=object).reshape(scores.shape)
    flags = np.asarray([r['normalized_correct'] for r in labels], dtype=bool).reshape(scores.shape)
    z, calibration = loo_standardize(scores)
    policies = replay_weights(qids, answers, flags, z, lengths, BETAS)
    original = read_json(audit_path)
    if (original['source_sha256']['pilot_summary'] != digest(source/'summary.json')
            or original['source_sha256']['pilot_split'] != digest(manifest)
            or original['source_sha256']['updated_judge'] != digest(Path(__file__).with_name('math_pilot_data.py'))):
        raise ValueError('Replay inputs differ from the cleaned pilot audit')
    audit = original['metrics_non_mcq']['clean_normalized']
    if (policies[0]['winner_correct_qids'] != audit['winner_correct_qids']
            or [q for q, flag in zip(qids, flags.any(axis=0)) if flag] != audit['covered_qids']):
        raise ValueError('Clean score or baseline plurality differs from the audited panel')
    return {'summary_sha256': digest(source/'summary.json'), 'manifest_sha256': digest(manifest),
            'audit_sha256': digest(audit_path), 'judge_sha256': original['source_sha256']['updated_judge'],
            'qids': qids, 'uniform_covered_but_wrong_qids': audit['covered_but_wrong_qids'],
            'score': 'mean pre-box KL(U||p) as archived, standardized on unlabeled other questions (LOO-Q)',
            'weight': 'round(1000*exp(beta*clip(z, -2, 2))), missing score z=0',
            'bound': 'round(1000*exp(2*beta)); predefined for every possible unseen ballot',
            'missing_scores': int((~np.isfinite(scores)).sum()), 'primary_exploratory_beta': .25,
            'normalization': dict(zip(map(str, qids), calibration)), 'policies': policies,
            'scope': 'Historical cleaned development panel only. All beta points are reported; no test selection. '
                     'Prefix replay counts a fixed bank and does not measure online GPU savings.'}


def markdown(data):
    lines = ['# MATH 先导 self-certainty 加权回放', '',
             '仅重放已保存的 62 道非多选题（每题 20 票），沿用清洗版数值/符号分组。'
             '归一化仅用其余题未标注的置信度，缺失票取中性分数，权重严格为正整数。'
             '按原顺序派票，使用预设单张未见票的最大质量认证。', '',
             '| β | 精度 | 较均匀 Δ pp [95% CI] | 救题 | 损题 | 平均调用 | 前缀 tokens | 翻转 |',
             '|---:|---:|---:|---|---|---:|---:|---:|']
    for row in data['policies']:
        low, high = row['paired_question_bootstrap_95_pp']
        lines.append(f'| {row["beta"]:g} | {row["accuracy_pct"]:.2f}% | {row["accuracy_delta_pp"]:+.2f} '
                     f'[{low:+.2f}, {high:+.2f}] | {row["rescued_qids"]} | {row["lost_qids"]} | '
                     f'{row["mean_calls"]:.2f} | {row["prefix_tokens"]:,} | {row["exact_flips"]} |')
    lines += ['', 'β=.25 为此次探索性主读数，其余为敏感性。回放使用固定票箱，报告调用和 token。']
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'manifest', 'audit', 'out'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    args = parser.parse_args()
    result = replay(args.source, args.manifest, args.audit)
    atomic_json(args.out, result)
    args.out.with_suffix('.md').write_text(markdown(result))


if __name__ == '__main__':
    main()
