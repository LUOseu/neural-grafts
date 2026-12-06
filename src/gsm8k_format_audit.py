#!/usr/bin/env python3
"""CPU replay of frozen GSM8K ballots and question-matched feature diagnostics."""

import argparse
from collections import Counter
from decimal import Decimal
import importlib.util
from pathlib import Path
import re

import numpy as np

from blackbox_factorial import paired
from contrastive_campaign import load_site
from contrastive_spectral import fit_probe, grouped_vote
from formal_discovery import atomic_json, digest, read_json


HERE = Path(__file__).resolve().parent
REWARD = (HERE.parents[1] / 'handoff_pkg/thrift-anchor-handoff/third_party/NeuralThickets'
          / 'utils/reward_score/gsm8k.py')
NUMBER = re.compile(r'-?(?:(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]*)?|\.[0-9]+)')


def numeric_answer(value):
    """Exact decimal equivalence of an already-extracted scalar; reject malformed syntax."""
    value = str(value).strip() if value is not None else ''
    if not NUMBER.fullmatch(value):
        return None
    return Decimal(value.replace(',', ''))


def canonical(value):
    if value is None:
        return ''
    if not value:
        return '0'
    text = format(value, 'f')
    return text.rstrip('0').rstrip('.') if '.' in text else text


def read_panel(source, panel, questions, draws, reward):
    folder = 'probe_' + panel
    rows, files, hashes = [], [], {}
    for path in sorted((source/'ballots'/folder).glob('*.json')):
        file = source/'hidden_features'/folder/(path.stem+'.npz')
        payload = read_json(path)
        if digest(file) != payload['feature_sha256']:
            raise ValueError(f'Feature hash mismatch: {file}')
        rows.extend(payload['rows'])
        files.append({'features': file})
        hashes[path.name] = {'ballots': digest(path), 'hidden': payload['feature_sha256']}
    expected = [(slot, q) for slot in range(draws) for q in range(len(questions))]
    if [(row['member'], row['q']) for row in rows] != expected:
        raise ValueError(f'{panel} does not contain the exact planned ballot panel')
    truth = [q['ground_truth'] for q in questions]
    answers = np.array([r['answer'] for r in rows], dtype=object)
    numeric = np.array([canonical(numeric_answer(a)) for a in answers], dtype=object)
    flags = np.array([r['correct'] for r in rows], dtype=bool)
    strict = []
    for row in rows:
        original = reward.extract_solution(row['text'], 'strict')
        if original is None:
            original = reward.extract_solution(row['text'], 'flexible')
        if (original or '') != row['answer']:
            raise ValueError(f'Archived answer extraction differs from the official scorer in {panel}')
        response = f'#### {row["answer"]}'
        gt = truth[row['q']]
        strict.append(bool(row['answer'] and (reward.compute_score(response, gt, 'strict')
                                             or reward.compute_score(response, gt, 'flexible'))))
    if not np.array_equal(flags, strict):
        raise ValueError(f'Archived flags differ from the official scorer in {panel}')
    n = len(questions)
    nums = np.array([canonical(numeric_answer(a)) for a in truth], dtype=object)
    if any(not val for val in nums):
        raise ValueError('A GSM8K ground truth could not be normalized to an exact decimal')
    numeric_flags = (numeric.reshape(-1, n) == nums).reshape(-1)
    return {'questions': questions, 'rows': rows, 'files': files, 'source_sha256': hashes,
            'answers': answers.reshape(-1, n), 'numeric': numeric.reshape(-1, n),
            'strict': flags.reshape(-1, n), 'math': numeric_flags.reshape(-1, n),
            'markers': {key: sum(r[key] is not None for r in rows) for key in ('think_end_step','answer_end_step')}}


def mixed_questions(panel):
    summary = Counter()
    per_q = []
    for q, item in enumerate(panel['questions']):
        strict, numeric = (panel[key][:, q] for key in ('strict','math'))
        math_mixed = bool(numeric.any() and not numeric.all())
        numeric_wrong = bool(np.any((panel['numeric'][:, q] != '') & ~numeric))
        format_flips = int(np.count_nonzero(numeric & ~strict))
        if math_mixed and numeric_wrong:
            summary['numeric_correct_and_incorrect'] += 1
        if not strict.any() or strict.all():
            continue
        category = 'only_format' if numeric.all() else 'numeric_disagreement' if numeric_wrong else 'also_unparsed'
        summary[f'strict_mixed_{category}'] += 1
        per_q.append({'q': q, 'source_row_id': item['source_row_id'], 'label': category,
                      'format_false_negatives': format_flips, 'official_correct_votes': int(strict.sum()),
                      'numeric_correct_votes': int(numeric.sum()), 'answers': dict(Counter(panel['answers'][:,q]))})
    return {'counts': dict(summary), 'strict_mixed_total': len(per_q), 'strict_mixed_questions': per_q,
            'format_false_negative_ballots': int(np.count_nonzero(panel['math'] & ~panel['strict'])),
            'strict_true_numeric_false_ballots': int(np.count_nonzero(panel['strict'] & ~panel['math']))}


def within_question_auc(score, panel, *, numeric_only):
    """Macro average ties-aware within-question concordance; bootstrap groups, not ballots."""
    scores = np.asarray(score).reshape(panel['math'].shape)
    positive = panel['math'] if numeric_only else panel['strict']
    eligible = (panel['numeric'] != '') if numeric_only else np.ones_like(positive)
    auc = {}
    pairs = 0
    for q in range(scores.shape[1]):
        right = scores[:, q][eligible[:,q] & positive[:,q]]
        wrong = scores[:, q][eligible[:,q] & ~positive[:,q]]
        if not (len(right) and len(wrong)):
            continue
        diff = right[:,None]-wrong[None,:]
        auc[q] = float(np.mean((diff > 0) + .5*(diff == 0)))
        pairs += diff.size
    values = list(auc.values())
    if not values:
        return {'mixed_questions': 0, 'pairs': 0, 'macro_auc': None, 'question_bootstrap_95': None, 'by_qid': {}}
    resampled = np.random.default_rng(416).choice(values, size=(6000,len(values)), replace=True).mean(axis=1)
    return {'mixed_questions': len(values), 'pairs': pairs, 'macro_auc': float(np.mean(values)),
            'question_bootstrap_95': np.quantile(resampled,[.025,.975]).tolist(), 'by_qid': auc}


def matched_delta(current, reference):
    qids = sorted(current['by_qid'])
    if qids != sorted(reference['by_qid']):
        raise ValueError('AUC contrasts need the identical mixed question set')
    if not qids:
        return None
    differences = np.array([current['by_qid'][q] - reference['by_qid'][q] for q in qids])
    simulated = np.random.default_rng(417).choice(differences, size=(6000,len(differences)), replace=True).mean(axis=1)
    return {'delta_auc': float(differences.mean()), 'question_bootstrap_95': np.quantile(simulated,[.025,.975]).tolist()}


def controls(panel):
    rows = panel['rows']
    return {'chance': np.zeros(len(rows)), 'negative_length': np.array([-r['tokens'] for r in rows]),
            'mean_logprob': np.array([r['mean_logprob'] for r in rows]),
            'self_certainty': np.array([r['self_certainty'] for r in rows])}


def numerical_probe_diagnostics(train, evaluations):
    keep = (train['numeric'] != '').reshape(-1)
    qids = np.array([r['q'] for r in train['rows']])
    models = {}
    results = {}
    for site in ('length_logprob','l14_mean','l27_mean','l27_last'):
        x = load_site(site, train['rows'], train['files'])
        for regime in ('strict','math'):
            mask = keep if regime == 'math' else np.ones(len(keep),dtype=bool)
            model = fit_probe(x[mask], train[regime].reshape(-1)[mask], qids[mask], kind='fisher', ridge=1.)
            models[site, regime] = model
    for name, panel in evaluations.items():
        scores = controls(panel)
        with np.load(panel['files'][0]['features'], allow_pickle=False) as f:
            available = set(f.files)
        for (site, regime), model in models.items():
            if site == 'length_logprob' or site in available:
                x = load_site(site, panel['rows'], panel['files'])
                scores[f'{site}_fit_{regime}'] = model.predict(x)
        site_results = {key: within_question_auc(value,panel,numeric_only=True) for key,value in scores.items()}
        for details in site_results.values():
            details['delta_vs_logprob'] = matched_delta(details,site_results['mean_logprob'])
            details['delta_vs_self_certainty'] = matched_delta(details,site_results['self_certainty'])
        results[name] = {'retained_sites': sorted(available), 'numerical_auc': site_results}
    return results


def strict_and_numeric_replays(source, test, selected, archive):
    rows, files = test['rows'], test['files']
    confidence_settings = selected['simple_confidence']
    cases = {'uniform': (0., np.zeros(len(rows))),
             'simple_confidence': (confidence_settings['beta'],
                                   (controls(test)['self_certainty']-confidence_settings['mean'])
                                   / confidence_settings['scale'])}
    for name, proposal in selected['selected'].items():
        x = load_site(proposal['site'],rows,files)
        with np.load(source/f'probe_{name}.npz', allow_pickle=False) as fit:
            score = (np.einsum('ij,j->i', x-fit['feature_center'], fit['direction'])-fit['location'])/fit['scale']
        cases[name] = (proposal['beta'], score)
    replay = {}
    for mode, field in (('official','answers'), ('numeric','numeric')):
        correct = test['strict' if mode == 'official' else 'math']
        arms = {}
        for name, (beta,scores) in cases.items():
            result = grouped_vote(test[field], correct, scores.reshape(correct.shape), beta=beta)
            wins, coverage = result['wins'], result['coverage']
            if mode == 'official':
                previous = archive['test_arms']['20'][name]
                if (previous['winner'] != result['winner'].tolist() or previous['wins'] != wins.tolist()
                        or previous['coverage'] != coverage.tolist()):
                    raise ValueError(f'Official replay diverges for {name}')
            arms[name] = {'winner': result['winner'].tolist(), 'wins': wins.tolist(), 'coverage': coverage.tolist(),
                          'accuracy_pct': float(100*wins.mean()), 'coverage_pct': float(100*coverage.mean()),
                          'loss_pp': float(100*np.mean(coverage & ~wins)), 'exact_flips': result['flips']}
        for record in arms.values():
            record['paired_against_uniform'] = paired(record['wins'],arms['uniform']['wins'])
        replay[mode] = arms
    return replay


def audit(source, frozen_split):
    split = read_json(frozen_split)
    contract = read_json(source/'contract.json')
    if digest(frozen_split) != contract['split_sha256']:
        raise ValueError('Input does not match the frozen GSM8K question panel')
    spec = importlib.util.spec_from_file_location('frozen_gsm8k_reward', REWARD)
    reward = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reward)
    panels = {name: read_panel(source,name,split[name],draws,reward)
              for name,draws in (('support',8),('dev',20),('test',20))}
    selected = read_json(source/'probes_frozen.json')
    test = panels['test']
    replays = strict_and_numeric_replays(source, test, selected, read_json(source/'spectral_summary.json'))
    key_questions = []
    for q,item in enumerate(test['questions']):
        official = replays['official']
        if official['uniform']['coverage'][q] and not official['uniform']['wins'][q]:
            old,hidden = official['uniform']['winner'][q],official['hidden']['winner'][q]
            flip = bool(official['hidden']['wins'][q])
            format_only = numeric_answer(old) == numeric_answer(item['ground_truth'])
            diff = {'q':q, 'source_row_id':item['source_row_id'],'ground_truth':item['ground_truth'],
                    'official_uniform_answer':old,'official_hidden_answer':hidden,
                    'official_hidden_rescue':flip,'official_uniform_is_numeric_match':format_only,
                    'numerical_uniform_answer':replays['numeric']['uniform']['winner'][q],
                    'numerical_hidden_answer':replays['numeric']['hidden']['winner'][q]}
            key_questions.append(diff)
    normalized_discordance = []
    normalized = replays['numeric']
    for q, item in enumerate(test['questions']):
        if normalized['uniform']['wins'][q] != normalized['hidden']['wins'][q]:
            normalized_discordance.append({'q': q, 'source_row_id': item['source_row_id'],
                'ground_truth': item['ground_truth'], 'uniform': normalized['uniform']['winner'][q],
                'hidden': normalized['hidden']['winner'][q], 'hidden_rescue': normalized['hidden']['wins'][q]})
    format_blind_frozen_winners = {}
    for name, row in replays['official'].items():
        wins = [numeric_answer(a) == numeric_answer(q['ground_truth'])
                for a, q in zip(row['winner'],test['questions'])]
        coverage = test['math'].any(axis=0)
        format_blind_frozen_winners[name] = {'accuracy_pct': float(100*np.mean(wins)),
                                             'loss_pp': float(100*np.mean(coverage & ~np.array(wins)))}
    matched_dev_sites = {row['site']: row for row in selected['dev_grid']
                         if row['site'] in ('l27_last','l27_think_end','l27_answer_end')
                         and (row['kind'],row['ridge'],row['rank'],row['beta']) == ('fisher',1.,None,1.)}
    return {'contract_sha256':digest(source/'contract.json'), 'split_sha256':digest(frozen_split),
            'reward_sha256':digest(REWARD), 'probes_sha256':digest(source/'probes_frozen.json'),
            'archives': {p: {'marker_counts':v['markers'],'ballots':len(v['rows']), 'batch_hashes':v['source_sha256']}
                         for p,v in panels.items()}, 'analysis': {p:mixed_questions(v) for p,v in panels.items()},
            'test_loss_questions_under_official_uniform':key_questions,'replay':replays,
            'official_frozen_winner_rescore_only': format_blind_frozen_winners,
            'normalized_vote_discordance': normalized_discordance, 'marker_dev_equivalence': matched_dev_sites,
            'diagnostic_auc':numerical_probe_diagnostics(panels['support'],{k:panels[k] for k in ('dev','test')})}


def markdown(data):
    s=data['analysis']['support']
    lines=['# GSM8K 末位格式审计', '', '所有结果来自已归档票箱和特征，0 GPU。官方冻结标签逐票复算。'
           '数值诊断只对已抽取的答案做精确 Decimal 等价并重建分组，不从推理正文重新找答案。', '',
           f'Strict mixed support {s["strict_mixed_total"]} 题，其中仅格式差 {s["counts"]["strict_mixed_only_format"]} 题，'
           f'真实数值分歧 {s["counts"]["strict_mixed_numeric_disagreement"]} 题。三个划分都没有记录闭合 think/answer marker。', '',
           '| 口径 | 组别 | 准确率 | 覆盖率 | 聚合损失 |', '|---|---|---:|---:|---:|']
    for mode,arms in data['replay'].items():
        for name,row in arms.items():
            lines.append(f'| {mode} | {name} | {row["accuracy_pct"]:.2f}% | {row["coverage_pct"]:.2f}% | {row["loss_pp"]:.2f} pp |')
    numeric_delta = data['replay']['numeric']['hidden']['paired_against_uniform']
    no_regroup = data['official_frozen_winner_rescore_only']['uniform']
    lines.extend(['', f'只重判原 uniform 赢家时，数值准确率 {no_regroup["accuracy_pct"]:.2f}%，'
                  f'覆盖内余量 {no_regroup["loss_pp"]:.2f} pp。数值重分组进一步减少错失。'
                  f'固定 hidden 权重重分组后相对数值 uniform 为 {numeric_delta["accuracy_delta_pp"]:+.2f} pp，'
                  f'{numeric_delta["rescued"]} 救 / {numeric_delta["lost"]} 损。', '',
                  '| 官方 uniform 损失题 q | 官方 uniform → hidden | 真值 | 官方 hidden 救题 | uniform 数值等价 |',
                  '|---:|---|---|---|---|'])
    for row in data['test_loss_questions_under_official_uniform']:
        lines.append(f'| {row["q"]} | `{row["official_uniform_answer"]}` → `{row["official_hidden_answer"]}` |'
                     f' `{row["ground_truth"]}` | {row["official_hidden_rescue"]} | {row["official_uniform_is_numeric_match"]} |')
    lines.extend(['','逐题 AUROC 只保留既有可解析正确数值又有可解析错误数值的题，每题等权。探针采用 support 拟合、'
                  '同题去均值、固定 Fisher ridge=1；这些是事后诊断。锁定 test 只存了 l27 末位与缺失 answer marker，无法测 non-end。','',
                  '| 划分 | 信号 | mixed 题 | AUROC [题级 bootstrap 95% CI] |', '|---|---|---:|---|'])
    for panel,diagnostics in data['diagnostic_auc'].items():
        for name,row in diagnostics['numerical_auc'].items():
            point=row['macro_auc']
            lo,hi=row['question_bootstrap_95'] or (0.,0.)
            lines.append(f'| {panel} | {name} | {row["mixed_questions"]} | '
                         + (f'{point:.3f} [{lo:.3f}, {hi:.3f}]' if point is not None else 'NA')+' |')
    return '\n'.join(lines)+'\n'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('--split',type=Path,default=HERE/'phase23_gsm8k_split_seed2861.json')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    result=audit(args.source,args.split)
    atomic_json(args.out,result)
    args.out.with_suffix('.md').write_text(markdown(result))


if __name__=='__main__':
    main()
