#!/usr/bin/env python3
"""Rejudge frozen MATH pilot ballots and audit held-out within-question discrimination."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from contrastive_spectral import fit_probe
from formal_discovery import atomic_json, digest, read_json

LAYERS = (14, 27)
SITES = tuple(f'l{layer}_{site}' for layer in LAYERS for site in ('pre_boxed', 'reasoning_mean'))
CONTROLS = ('self_certainty', 'mean_logprob', 'neg_length')
RESOLVED = {'value', 'symbolic', 'structured'}
CASES = (0, 9, 17, 23, 25, 37, 43, 59, 62)


def auc(scores, flags):
    delta = scores[flags, None] - scores[None, ~flags]
    return float(np.mean((delta > 0.) + .5 * (delta == 0.)))


def bootstrap(values, seed=218):
    values = np.asarray(values, dtype=float)
    indexes = np.random.default_rng(seed).integers(len(values), size=(6000, len(values)))
    return np.quantile(values[indexes].mean(axis=1), [.025, .975]).tolist()


def auc_summary(values):
    if not values:
        return {'questions': 0, 'macro_auc': None, 'question_bootstrap_95': None, 'by_question': {}}
    values = {str(key): value for key, value in values.items()}
    scores = list(values.values())
    return {'questions': len(values), 'macro_auc': float(np.mean(scores)),
            'question_bootstrap_95': bootstrap(scores), 'by_question': values}


def paired_question_audits(current, reference):
    x, y = (row['by_question'] for row in (current, reference))
    if x.keys() != y.keys():
        raise ValueError('Both diagnostics require the same question population')
    if not x:
        return {'delta_auc': None, 'question_bootstrap_95': None}
    differences = [value - y[q] for q, value in x.items()]
    return {'delta_auc': float(np.mean(differences)), 'question_bootstrap_95': bootstrap(differences)}


def mixed_mask(qids, correct, eligible):
    qset = np.unique(qids[eligible])
    return np.array([q for q in qset if np.any(eligible & (qids == q) & correct)
                     and np.any(eligible & (qids == q) & ~correct)])


def leave_question_out(x, qids, correct, eligible, fit=fit_probe):
    """Hold out whole questions. Regularization and layer/site are never selected here."""
    mixed = mixed_mask(qids, correct, eligible)
    if len(mixed) < 2:
        return auc_summary({})
    eligible = eligible & np.isin(qids, mixed)
    results = {}
    for q in mixed:
        train, test = eligible & (qids != q), eligible & (qids == q)
        probe = fit(x[train], correct[train], qids[train], kind='fisher', ridge=1.)
        results[int(q)] = auc(probe.predict(x[test]), correct[test])
    return auc_summary(results)


def confidence_auc(score, qids, correct, eligible):
    results = {}
    for q in mixed_mask(qids, correct, eligible):
        at_q = eligible & (qids == q)
        results[int(q)] = auc(score[at_q], correct[at_q])
    return auc_summary(results)


def plurality_metrics(by_question):
    questions = []
    for q, ballots in sorted(by_question.items()):
        counts = Counter(answer for answer, _ in ballots if answer)
        correct = {answer: set() for answer in counts}
        for key, flag in ballots:
            if key:
                correct[key].add(bool(flag))
        if any(len(values) > 1 for values in correct.values()):
            raise ValueError(f'Incompatible labels within one vote group at q={q}')
        tops = [answer for answer, count in counts.most_common() if count == max(counts.values())]
        first = tops[0] if tops else ''
        is_true = bool(first and True in correct[first])
        eligible_tie = any(True in correct[key] for key in tops)
        questions.append({'q': q, 'winner': first, 'winner_votes': counts[first], 'correct': is_true,
                          'coverage': any(flag for _, flag in ballots), 'correct_votes': sum(flag for _, flag in ballots),
                          'abstentions': sum(not key for key, _ in ballots), 'tied_for_first': len(tops) > 1,
                          'correct_in_top_group': eligible_tie,
                          'groups': [{'answer_key': key, 'count': value, 'correct': True in correct[key]}
                                     for key, value in counts.most_common()]})
    n = len(questions)
    covered = [row['q'] for row in questions if row['coverage']]
    wins = [row['q'] for row in questions if row['correct']]
    losses = sorted(set(covered) - set(wins))
    strict_win = sum(row['correct'] and not row['tied_for_first'] for row in questions)
    tie_win = sum(row['correct_in_top_group'] for row in questions)
    return {'questions': n, 'accuracy_pct': 100*len(wins)/n, 'coverage_pct': 100*len(covered)/n,
            'aggregation_loss_pp': 100*len(losses)/n,
            'winner_correct_qids': wins, 'covered_qids': covered, 'covered_but_wrong_qids': losses,
            'loss_qid_bootstrap_95_pp': [t*100 for t in bootstrap([q in losses for q in by_question])],
            'strict_win_lower_pct': 100*strict_win/n, 'favorable_tie_upper_pct': 100*tie_win/n,
            'by_question': questions}


def read_archive(source, manifest):
    contract_path, summary_path = source/'contract.json', source/'summary.json'
    contract, summary = read_json(contract_path), read_json(summary_path)
    data = read_json(manifest)
    if (contract['split_sha256'] != digest(manifest) or summary['contract_sha256'] != digest(contract_path)
            or summary['status'] != 'COMPLETE' or (contract['questions'], contract['draws']) != (64, 20)):
        raise ValueError('Expected the original complete frozen MATH dev pilot')
    rows, features = [], {site: [] for site in SITES}
    covered = summary['covered_file_hashes']
    for name, saved in sorted(covered.items()):
        path, feature = source/'ballots'/f'{name}.json', source/'features'/f'{name}.npz'
        if digest(path) != saved['ballots_sha256'] or digest(feature) != saved['features_sha256']:
            raise ValueError(f'Pilot receipt differs from original digest: {name}')
        record = read_json(path)
        if record['features_sha256'] != saved['features_sha256']:
            raise ValueError(f'Ballot does not bind its feature archive: {name}')
        rows.extend(record['rows'])
        with np.load(feature, allow_pickle=False) as archive:
            for site in SITES:
                if len(archive[site]) != len(record['rows']):
                    raise ValueError(f'Unaligned feature batch: {name} / {site}')
                features[site].append(archive[site])
    if [(row['member'], row['q']) for row in rows] != [(member,q) for member in range(20) for q in range(64)]:
        raise ValueError('Missing or duplicate question-by-draw pair')
    return data['dev'], rows, {site: np.concatenate(parts) for site, parts in features.items()}


def aligned_metrics(grade_rows, kept):
    output = {}
    for name, answer, flag in (
        ('official', 'strict_answer', 'strict_correct'),
        ('original_normalized', 'original_key', 'original_correct'),
        ('clean_normalized', 'normalized_key', 'normalized_correct'),
    ):
        output[name] = plurality_metrics({
            q: [(cell[answer], cell[flag]) for cell in grade_rows[q]]
            for q in kept})
    return output


def audit(source, manifest):
    from math_pilot_data import grade, has_embedded_choices

    questions, rows, features = read_archive(source, manifest)
    qids = np.array([row['q'] for row in rows])
    controls = {f'{scope}_{control}': np.array([
        np.nan if (value := row['outcomes']['2048'][key]) is None else value for row in rows])
        for scope in ('full', 'pre_boxed') for control in CONTROLS
        for key in [control if scope == 'full' else f'pre_boxed_{control}']}
    grades, by_question = [], {q: [] for q in range(len(questions))}
    for row in rows:
        previous = row['outcomes']['2048']
        current = grade(row['text'], questions[row['q']])
        if (current['strict_answer'], current['strict_correct']) != (previous['strict_answer'], previous['strict_correct']):
            raise ValueError(f'Updated parsing changed archived strict scoring at q={row["q"]}')
        current |= {'original_key': previous['normalized_key'], 'original_correct': previous['normalized_correct']}
        grades.append(current)
        by_question[row['q']].append(current)
    excluded = [q for q, item in enumerate(questions) if has_embedded_choices(item['problem'])]
    kept = sorted(set(by_question) - set(excluded))
    metrics = aligned_metrics(by_question, kept)
    all_metrics = aligned_metrics(by_question, by_question)
    y = np.array([x['normalized_correct'] for x in grades], dtype=bool)
    complete_features = np.logical_and.reduce([np.isfinite(array).all(axis=1) for array in features.values()])
    complete_confidence = np.logical_and.reduce([np.isfinite(score) for score in controls.values()])
    eligible = (np.isin(qids, kept) & complete_features & complete_confidence
                & np.array([g['normalized_kind'] in RESOLVED and g['gold_kind'] in RESOLVED for g in grades]))
    results = {name: confidence_auc(scores, qids, y, eligible) for name, scores in controls.items()}
    for site, values in features.items():
        results[site] = leave_question_out(values, qids, y, eligible)
    mixed = mixed_mask(qids, y, eligible)
    cases = {}
    for q in sorted(set(CASES) | set(metrics['clean_normalized']['covered_but_wrong_qids'])):
        outcomes = {name: values['by_question'][q] for name, values in all_metrics.items()}
        counts = Counter((g['normalized_answer'], g['strict_correct'], g['original_correct'], g['normalized_correct'])
                         for g in by_question[q])
        cases[str(q)] = {'source_row_id': questions[q]['source_row_id'],
                         'answer': questions[q]['ground_truth'], 'excluded_choice_item': q in excluded,
                         'outcomes': outcomes, 'raw_answers': [
            {'answer': text, 'official_correct': strict, 'original_normalized_correct': original,
             'clean_normalized_correct': refined, 'count': count}
            for (text, strict, original, refined), count in counts.most_common()]}
    return {'source_sha256': {'pilot_contract': digest(source/'contract.json'),
                            'pilot_summary': digest(source/'summary.json'), 'pilot_split': digest(manifest),
                            'updated_judge': digest(Path(__file__).with_name('math_pilot_data.py'))},
            'metrics_non_mcq': metrics, 'metrics_all64_diagnostic': all_metrics,
            'excluded_choice_qids': excluded, 'case_audit': cases,
            'auc': {'question_ids': mixed.tolist(), 'eligible_rows': int(eligible.sum()), 'scores': results,
                    'hidden_minus_pre_boxed_certainty': {
                        site: paired_question_audits(results[site], results['pre_boxed_self_certainty']) for site in SITES},
                    'hidden_minus_full_certainty': {
                        site: paired_question_audits(results[site], results['full_self_certainty']) for site in SITES},
                    'scope': 'Post-hoc dev diagnostic. Fixed Fisher ridge=1, fit on other matched mixed questions only. '
                             'Bootstrap over held-out question AUCs does not refit overlapping training folds.'}}


def fmt(score):
    if score['macro_auc'] is None:
        return '—'
    lo, hi = score['question_bootstrap_95']
    return f'{score["macro_auc"]:.3f} [{lo:.3f}, {hi:.3f}]'


def markdown(data):
    lines = ['# MATH L3–5 解析复审与 LOO-Q',
             '', '固定先导票箱，2,048 token / 20 票。逐个核验原票箱和特征文件 SHA-256。',
             '', f'主口径去掉嵌入多选题 {data["excluded_choice_qids"]}，整份 64 题保留作敏感性诊断。',
             '', '| 口径 | 题数 | 精度 | 覆盖 | 聚合损失 | 覆盖内投错题 |',
             '|---|---:|---:|---:|---:|---|']
    for panel, key in [('非多选','metrics_non_mcq'), ('全先导','metrics_all64_diagnostic')]:
        for name, cell in data[key].items():
            lines.append(f'| {panel} {name} | {cell["questions"]} | {cell["accuracy_pct"]:.2f}% | '
                         f'{cell["coverage_pct"]:.2f}% | {cell["aggregation_loss_pp"]:.2f} pp | '
                         f'{cell["covered_but_wrong_qids"]} |')
    lines += ['', '## 逐题解析', '', '| q | 原判对票 | 原规范化对票 | 修正对票 | 修正赢家 |',
              '|---:|---:|---:|---:|---|']
    for q, review in data['case_audit'].items():
        scores = review['outcomes']
        refined = scores['clean_normalized']
        lines.append(f'| {q} | {scores["official"]["correct_votes"]}/20 | '
                     f'{scores["original_normalized"]["correct_votes"]}/20 | {refined["correct_votes"]}/20 | '
                     f'{"正确" if refined["correct"] else "错误"}'
                     f'{"，最高票平局" if refined["tied_for_first"] else ""} |')
    a = data['auc']
    lines += ['', '## 同题辨别', '', f'匹配 panel 有 {len(a["question_ids"])} 道混合题。排除解析回退、弃权、'
              '无 marker 或缺测票。隐状态探针以固定 Fisher ridge=1 留一整题拟合，同题 AUC 后按题宏平均。'
              '区间是对固定 LOO 预测的题级重采样，训练折重叠的额外不确定性仍在。'
              '全程置信度使用了更多 token，仅作为实用对照。', '',
              '| 信号 | AUROC [95% CI] | 相对同信息 self-certainty 的 Δ [95% CI] |',
              '|---|---|---|']
    for name, score in a['scores'].items():
        delta = a['hidden_minus_pre_boxed_certainty'].get(name)
        diff = '—' if not delta or delta['delta_auc'] is None else (
            f'{delta["delta_auc"]:+.3f} [{delta["question_bootstrap_95"][0]:+.3f}, '
            f'{delta["question_bootstrap_95"][1]:+.3f}]')
        lines.append(f'| {name} | {fmt(score)} | {diff} |')
    return '\n'.join(lines)+'\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source','manifest','out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.source, args.manifest)
    atomic_json(args.out, result)
    args.out.with_suffix('.md').write_text(markdown(result))
    print(markdown(result), flush=True)


if __name__ == '__main__':
    main()
