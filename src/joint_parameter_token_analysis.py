#!/usr/bin/env python3
"""Audit joint parameter–token mechanisms from complete, frozen ballot matrices."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import fcntl
from itertools import product
from math import log2
from pathlib import Path
import time

import numpy as np

from blackbox_archive import ballot_matrix, pairwise_error
from blackbox_factorial import paired, replay, rng_slot, ticket_path
from dual_axis_tandem import stable_slot
from formal_discovery import atomic_json, digest, read_json


def estimate(values, bootstrap):
    if values is None:
        return None
    return {'mean': float(np.mean(values)), 'question_bootstrap_95': np.quantile(
        np.asarray(values)[bootstrap].mean(axis=-1), [.025, .975]).tolist()}


def cross_pair_mean(model_means):
    models = model_means.shape[0]
    return (model_means.sum(axis=0)**2 - (model_means**2).sum(axis=0)) / (models * (models-1))


def average_pair_covariance(traces, index=None):
    """traces[member, replicate stratum, question] scores each member pairing within a stratum."""
    if index is None:
        return float((cross_pair_mean(traces).mean(axis=-1)-cross_pair_mean(traces.mean(axis=-1))).mean())
    return (cross_pair_mean(traces)[:, index].mean(axis=-1)
            - cross_pair_mean(traces[:, :, index].mean(axis=-1))).mean(axis=0)


def compare_cross_covariance(candidate, base, reps=2000):
    if candidate.shape[-1] != base.shape[-1] or candidate.shape[0] < 2 or base.shape[1] < 2:
        raise ValueError('Covariance contrast needs a full shared test with distinct experts and repeated base draws')
    q = candidate.shape[-1]
    candidate_trace = candidate.mean(axis=1)[:, None, :]
    base_trace = np.moveaxis(base, 1, 0)
    base_same, candidate_cross = map(average_pair_covariance, (base_trace, candidate_trace))
    index = np.random.default_rng(2861).integers(q, size=(reps, q))
    delta = average_pair_covariance(candidate_trace, index)-average_pair_covariance(base_trace, index)
    return {'candidate_cross': candidate_cross, 'base_same': base_same,
            'delta_candidate_minus_base': candidate_cross-base_same,
            'paired_question_bootstrap_95': np.quantile(delta, [.025, .975]).tolist()}


def variance_panel(y, deterministic=False, reps=2000):
    """y[expert, independent token draw, question] is binary correctness."""
    y = np.asarray(y, dtype=float)
    m, r, q = y.shape
    if min(y.shape) < 1 or not np.isin(y, [0, 1]).all():
        raise ValueError('Expected a complete nonempty binary correctness cube')
    p = y.mean(axis=1)
    grand = p.mean(axis=0)
    naive_between = p.var(axis=0, ddof=0)
    naive_within = (p*(1-p)).mean(axis=0)
    if not np.allclose(naive_between + naive_within, grand*(1-grand), atol=1e-12):
        raise ArithmeticError('Empirical per-question law-of-total-variance mismatch')
    inds = np.random.default_rng(2861).integers(q, size=(reps, q))
    within = np.zeros(q) if deterministic else y.var(axis=1, ddof=1).mean(axis=0) if r > 1 else None
    between = (np.zeros(q) if m == 1 else naive_between - (1-1/m)*within/r
               if within is not None else None)
    cross, same = None, None
    if m > 1:
        # Distinct fixed experts, independently sampled conditional on their shared question.
        # E_Q p_m(q)*p_n(q) minus E_Q p_m(q) * E_Q p_n(q), averaged over m != n.
        cross = {'mean': average_pair_covariance(p[:, None, :]), 'question_bootstrap_95':
                 np.quantile(average_pair_covariance(p[:, None, :], inds), [.025, .975]).tolist()}
    if r > 1:
        draw_traces = np.moveaxis(y, 1, 0)
        same = {'mean': average_pair_covariance(draw_traces), 'question_bootstrap_95':
                np.quantile(average_pair_covariance(draw_traces, inds), [.025, .975]).tolist()}
    elif deterministic:
        same = {
            'mean': float(p.var(axis=1).mean()),
            'question_bootstrap_95': np.quantile(p[:, inds].var(axis=-1).mean(axis=0), [.025, .975]).tolist()}
    committee = None
    if within is not None and same is not None and (cross is not None or m == 1):
        within_share = float(within.mean() / (m*r))
        same_share = same['mean']/m
        cross_share = (m-1)*cross['mean']/m if cross is not None else 0.
        committee = {'within_sampling_component': within_share, 'same_weight_question_component': same_share,
                     'cross_weight_question_component': cross_share, 'estimated_vote_share_variance': within_share+same_share+cross_share}
    return {
        'experts': m, 'independent_draw_slots_per_expert': r, 'questions': q,
        'empirical': {'between_experts': float(naive_between.mean()), 'within_expert': float(naive_within.mean()),
                      'total_variance': float((grand*(1-grand)).mean())},
        'statistics': {
            'between_experts': estimate(between, inds), 'within_decode': estimate(within, inds),
            'cross_expert_covariance_over_questions': cross,
            'same_expert_covariance_over_questions': same,
            'conditional_covariance_random_distinct_expert_ids': estimate(
                -between/(m-1) if between is not None and m > 1 else None, inds),
        },
        'committee_mean_variance': committee,
        'per_question': {'between_experts': between.tolist() if between is not None else None,
                         'within_decode': within.tolist() if within is not None else None}
    }


def dispersion(rows):
    wrong = Counter(row['answer'] for row in rows if row['answer'] not in ('', None) and not row['correct'])
    wrong_valid = sum(wrong.values())
    top = max(wrong.values(), default=0)
    gold = sum(row['correct'] for row in rows)
    return {'gold_votes': gold, 'valid_wrong_votes': wrong_valid,
            'abstentions': sum(row['answer'] in ('', None) for row in rows),
            'top_wrong_votes': top, 'top_wrong_over_all_votes': top/len(rows),
            'top_wrong_given_valid_wrong': top/wrong_valid if wrong_valid else None,
            'wrong_entropy_bits': -sum((count/wrong_valid)*log2(count/wrong_valid)
                                       for count in wrong.values()) if wrong_valid else None,
            'gold_minus_top_wrong_votes': gold-top}


def margin_audit(votes, winners, weights=None):
    """Bounds for any fixed tie policy, considering only answers eligible to win."""
    weights = list(weights) if weights is not None else [1] * len(votes)
    if len(weights) != len(votes) or min(weights) <= 0:
        raise ValueError('Expected one positive mass per ballot slot')
    rows = []
    for q, (ballots, win) in enumerate(zip(zip(*votes), winners)):
        gold, wrong = Counter(), Counter()
        for row, weight in zip(ballots, weights):
            if row['answer'] not in ('', None):
                (gold if row['correct'] else wrong)[row['answer']] += weight
        if gold.keys() & wrong.keys():
            raise ValueError('An answer group cannot have conflicting correctness under the frozen judge')
        top_gold, top_wrong = (max(counter.values(), default=0) for counter in (gold, wrong))
        margin = top_gold-top_wrong
        guaranteed = bool(top_gold and margin > 0)
        possible = bool(top_gold and margin >= 0)
        if not guaranteed <= bool(win) <= possible:
            raise ValueError(f'Frozen winner disagrees with full vote mass at question {q}')
        rows.append({'q': q, 'gold_mode_mass': top_gold, 'wrong_mode_mass': top_wrong, 'margin': margin,
                     'gold_eligible_tie': bool(top_gold and margin == 0), 'winner_correct': bool(win),
                     'all_abstentions': not gold and not wrong})
    n = len(rows)
    positive = sum(row['margin'] > 0 for row in rows)
    ties = sum(row['gold_eligible_tie'] for row in rows)
    return {'mass_total': sum(weights), 'positive_margin': positive, 'gold_eligible_ties': ties,
            'tie_wins': sum(row['gold_eligible_tie'] and row['winner_correct'] for row in rows),
            'negative_margin': sum(row['margin'] < 0 for row in rows),
            'all_abstentions': sum(row['all_abstentions'] for row in rows),
            'worst_case_accuracy_pct': 100*positive/n, 'best_case_accuracy_pct': 100*(positive+ties)/n,
            'mean_margin_all_ballots_fraction': float(np.mean([row['margin'] for row in rows]))/sum(weights),
            'by_question': rows}


def difference(current, control):
    keys = ('top_wrong_over_all_votes', 'top_wrong_given_valid_wrong', 'wrong_entropy_bits', 'gold_votes',
            'gold_minus_top_wrong_votes')
    return {key: current[key]-control[key] if current[key] is not None and control[key] is not None else None
            for key in keys}


def separation(base, greedy, warm, source_ids):
    if not (len(base['winners']) == len(greedy['winners']) == len(warm['winners']) == len(source_ids)):
        raise ValueError('Endpoints must share the complete ordered question set')
    if len(set(greedy['experts'])) != len(greedy['experts']):
        raise ValueError('Greedy comparison requires one deterministic ballot per expert')
    quadrants = {f'{left}{right}': {'questions': 0, 'warm_wins': 0} for left, right in product((0, 1), repeat=2)}
    core, rows = [], []
    for q, (base_winner, greedy_winner, warm_winner) in enumerate(
            zip(base['winners'], greedy['winners'], warm['winners'])):
        quadrant = f'{int(base_winner)}{int(greedy_winner)}'
        quadrants[quadrant]['questions'] += 1
        quadrants[quadrant]['warm_wins'] += int(warm_winner)
        if quadrant != '00':
            continue
        groups = [[ticket[q] for ticket in arm['answers']] for arm in (base, greedy, warm)]
        b, g, w = (dispersion(group) for group in groups)
        greedy_gold = {model: bool(ballot['correct']) for model, ballot in zip(greedy['experts'], groups[1])}
        warm_draws = defaultdict(list)
        for model, ballot in zip(warm['experts'], groups[2]):
            warm_draws[model].append(bool(ballot['correct']))
        covered = {model: draws for model, draws in warm_draws.items() if model in greedy_gold}
        releases = [model for model, draws in covered.items() if any(draws) and not greedy_gold[model]]
        row = {'q': q, 'source_row_id': source_ids[q], 'warm_winner_correct': bool(warm_winner),
               'base': b, 'greedy': g, 'warm': w, 'warm_minus_base': difference(w, b),
               'warm_minus_greedy': difference(w, g), 'matched_expert_releases': releases,
               'matched_expert_correct_frequencies': [
                   {'expert': model, 'warm_correct': sum(draws), 'warm_draws': len(draws),
                    'greedy_correct': greedy_gold[model]} for model, draws in sorted(covered.items())],
               'unmatched_warm_experts': sorted(warm_draws.keys()-covered.keys())}
        rows.append(row)
        if warm_winner:
            core.append(row)
    def summarize_subset(selected):
        verified = {}
        for control in ('base', 'greedy'):
            ds = [row[f'warm_minus_{control}'] for row in selected]
            applicable = [d for d in ds if d['wrong_entropy_bits'] is not None]
            verified[control] = {
                'questions_with_valid_wrong_votes_in_both': len(applicable),
                'lower_top_wrong_mass_over_all_votes': sum(d['top_wrong_over_all_votes'] < 0 for d in ds),
                'higher_wrong_entropy': sum(d['wrong_entropy_bits'] > 0 for d in applicable),
                'both_lower_top_wrong_mass_and_higher_entropy': sum(
                    d['top_wrong_over_all_votes'] < 0 and d['wrong_entropy_bits'] > 0 for d in applicable),
                'both_lower_top_wrong_given_wrong_and_higher_entropy': sum(
                    d['top_wrong_given_valid_wrong'] < 0 and d['wrong_entropy_bits'] > 0 for d in applicable)}
        return {'n': len(selected), 'any_matched_expert_release': sum(bool(row['matched_expert_releases']) for row in selected),
                'gold_was_absent_in_greedy_roster': sum(row['greedy']['gold_votes'] == 0 for row in selected),
                'margin': 'Maximum correct-answer vote mass minus maximum wrong-answer mass, using frozen positive weights. A positive margin is sufficient for every tie rule; an eligible gold tie can win or lose; zero mass for all answers is an abstention.',
                'dispersion': verified}
    return {'quadrants': quadrants, 'core': summarize_subset(core), 'all_double_failure': summarize_subset(rows),
            'core_rows': core, 'double_failure_rows': rows,
            'paired_accuracy_vs_base': paired(warm['winners'], base['winners']),
            'paired_accuracy_vs_greedy': paired(warm['winners'], greedy['winners'])}


def correctness_cube(entry):
    by_model = defaultdict(list)
    for model, ballots in zip(entry['experts'], entry['answers']):
        by_model[model].append([row['correct'] for row in ballots])
    return np.array(list(by_model.values()))


def metrics(entry):
    y = correctness_cube(entry)
    covered = y.any(axis=(0, 1))
    correct = np.asarray(entry['winners'], dtype=bool)
    if np.any(correct & ~covered):
        raise ValueError('A correct winner must be present in its completed ballot stream')
    return {'accuracy_pct': float(100*correct.mean()), 'coverage_pct': float(100*covered.mean()),
            'aggregation_loss_pp': float(100*np.mean(covered & ~correct)),
            'temperature': entry['temperature'], 'error': pairwise_error(y.reshape(-1, y.shape[-1])),
            'margin': margin_audit(entry['answers'], entry['winners'], entry.get('weights')),
            'variance': variance_panel(y, deterministic=entry['temperature'] == 0.)}


def factorial_entries(folder, specs, n):
    entries, cache, receipts = {}, {}, {}
    for spec in specs:
        keys = [(i, d, spec['temperature']) for i, d in spec['tickets']]
        paths = [ticket_path(folder, 'test', *key) for key in keys]
        if not all(path.is_file() for path in paths):
            continue
        for key, path in zip(keys, paths):
            if key in cache:
                continue
            rows = [{k: r[k] for k in ('q','member','answer','correct','tokens')} for r in read_json(path)['rows']]
            i, d, _ = key
            if [row['q'] for row in rows] != list(range(n)) or any(row['member'] != rng_slot(i, d) for row in rows):
                raise ValueError(f'Unfrozen ticket IDs in {path}')
            cache[key], receipts[path.name] = rows, digest(path)
        result = replay(spec, cache, n)
        entries[spec['name']] = {'answers': [cache[key] for key in keys], 'winners': result['winner_correct'],
                                 'temperature': spec['temperature'], 'experts': [i for i, _ in spec['tickets']]}
    return entries, receipts


def dual_entries(folder, n):
    entries, receipts = {}, {}
    selection = read_json(folder/'locked_selection.json') if (folder/'locked_selection.json').is_file() else {}
    for label, policy in {'base_k50_batched': None, **selection}.items():
        path = folder/'test'/f'{label}.json'
        if not path.is_file():
            continue
        source = read_json(path)
        if [row['q'] for row in source['questions']] != list(range(n)):
            raise ValueError(f'Incomplete question panel in {path}')
        expert_ids = [-1]*source['k']
        if policy is not None:
            tickets = policy['tickets']
            if (source['voter_ids'] != [stable_slot(ticket) for ticket in tickets]
                    or source['temperature'] != policy['temperature']
                    or not source['vote_identity']['checked'] or source['vote_identity']['flips']):
                raise ValueError(f'Mismatched locked policy or flips in {path}')
            expert_ids = [i for i, _ in tickets]
        entries[label] = {'answers': ballot_matrix(source, n), 'winners': [q['correct'] for q in source['questions']],
                          'temperature': source['temperature'], 'experts': expert_ids, 'weights': source['weight_mass']}
        receipts[label] = digest(path)
    return entries, receipts, selection


def analyze(formal, factorial, dual):
    split_path = formal/'split.json'
    source_ids = [sample['source_row_id'] for sample in read_json(split_path)['test']]
    split_hash, pool_hash = digest(split_path), digest(formal/'discovery.json')
    marker = read_json(factorial/'contract.json')
    for manifest in (marker, read_json(dual/'contract.json')):
        if (manifest['split_sha256'], manifest['pool_sha256']) != (split_hash, pool_hash):
            raise ValueError('The two runs must share the frozen split and Stage-3 pool')
    fm, f_receipts = factorial_entries(factorial, marker['rules'], len(source_ids))
    dm, d_receipts, policies = dual_entries(dual, len(source_ids))
    contrasts = {}
    if 'base_1x20' in fm:
        for label, entry in fm.items():
            family = label.split('_', maxsplit=1)[0]
            endpoint = fm.get(f'{family}_20x1_greedy')
            if entry['temperature'] > 0 and endpoint is not None:
                contrasts[label] = separation(fm['base_1x20'], endpoint, entry, source_ids)
        for label, policy in policies.items():
            endpoint = fm.get(f'{policy["roster"]}_20x1_greedy')
            if label in dm and endpoint is not None:
                contrasts[f'dual/{label}'] = separation(fm['base_1x20'], endpoint, dm[label], source_ids)
    measured = {label: metrics(entry) for label, entry in fm.items()}
    measured_dual = {label: metrics(entry) for label, entry in dm.items()}
    if 'base_1x20' in fm:
        base = correctness_cube(fm['base_1x20'])
        for entries, results in ((fm, measured), (dm, measured_dual)):
            for label, entry in entries.items():
                if len(set(entry['experts'])) > 1:
                    results[label]['cross_vs_base_same'] = compare_cross_covariance(correctness_cube(entry), base)
    return {'updated_utc': datetime.now(timezone.utc).isoformat(), 'n': len(source_ids), 'split_sha256': split_hash,
            'factorial': measured, 'dual': measured_dual, 'separation': contrasts,
            'factorial_ticket_sha256': f_receipts, 'dual_receipt_sha256': d_receipts,
            'complete': len(fm) == len(marker['rules']) and len(dm) == 4,
            'measurement_definition': {
                'outcome': 'Binary correctness per judge-normalized ballot, with abstentions counted as incorrect.',
                'bootstrap': 'Resample questions with all paired votes, frozen rosters and RNG draws retained.',
                'between': 'E_Q Var_m p_m(Q); deduct (1-1/M)*within/R from plug-in between when R>1, iid conditional sampling.',
                'within': 'E_Q E_m p_m(Q)*(1-p_m(Q)); sample variance for R>1, zero at T=0 under deterministic decode.',
                'cross': 'Average over distinct fixed models of Cov_Q[p_m(Q),p_n(Q)]. IID conditional draws have zero conditional covariance; across-question difficulty can produce positive Cov_cross. This covariance is not an additive remainder of the per-ballot variance.',
                'committee': 'For the equal-weight mean correctness share, estimated Var = within/(M*R) + same/M + (M-1)*cross/M. This identity concerns the true-answer vote share, not the nonlinear winning answer.',
                'same': 'Same fixed expert, two independently sampled token draws, averaged covariance over questions. Defines the base reference at M=1; greedy uses repeated identical outputs by determinism.',
                'single_draw': 'R=1 warm cannot separate latent between and within. Across fixed model pairs, average cross covariance remains estimable over questions under conditional independence.',
                'margin': 'Maximum correct-answer vote mass minus maximum wrong-answer mass, using frozen positive weights. A positive margin is sufficient for every tie rule; an eligible gold tie can win or lose; zero mass for all answers is an abstention.',
                'dispersion': 'Wrong-mode top mass uses all ballots as denominator; conditional wrong mass and entropy additionally exclude abstentions and correct ballots.',
                'unlock': 'At least one sampled correct answer under an expert that produced a wrong greedy ballot, same expert and question. Supports finite-draw release; no claim about latent next-token sequence ranking or cause.',
                'cross_run': 'Dual selected arms have a separately generated greedy endpoint and Base 1x20 from the locked factorial; their own tuned live Base K50 is reported separately.',
                'selection': 'Separation core conditions on two endpoint failures and a warm win. Also report all double failures to avoid mistaking conditional description for a causal effect.',
            }}


def markdown(data):
    def value(stat):
        return f'{stat["mean"]:.4f}' if stat is not None else 'NA'
    lines = ['# 参数 × Token 缩放机制审计', '',
             f'冻结测试题 **{data["n"]}** 道，固定 20 票 **{len(data["factorial"])}/19** 格，Dual Axis **{len(data["dual"])}/4** 臂。', '',
             '| 臂 | T | 精度 % | 覆盖率 % | 聚合损失 pp | 错误相关 | 权重间方差 | 权重内方差 | 同权重题目协方差 | 跨权重题目协方差 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name, row in {**data['factorial'], **{f'dual/{k}': v for k, v in data['dual'].items()}}.items():
        stats = row['variance']['statistics']
        corr = row['error']['mean_error_pearson']
        corr = f'{corr:.3f}' if corr is not None else 'NA'
        lines.append(f'| {name} | {row["temperature"]:.2f} | {row["accuracy_pct"]:.2f} | {row["coverage_pct"]:.2f} | '
                     f'{row["aggregation_loss_pp"]:.2f} | {corr} | {value(stats["between_experts"])} | '
                     f'{value(stats["within_decode"])} | {value(stats["same_expert_covariance_over_questions"])} | '
                     f'{value(stats["cross_expert_covariance_over_questions"])} |')
    lines += ['', '| 臂 | 平均最高分正确答减最高分错答 / 总票质量 | 正差额 | 正确答可胜平票 | 平票实胜 | 拒绝所有平票 % | 接受所有可胜平票 % |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for name, row in {**data['factorial'], **{f'dual/{k}': v for k, v in data['dual'].items()}}.items():
        m = row['margin']
        lines.append(f'| {name} | {m["mean_margin_all_ballots_fraction"]:+.4f} | {m["positive_margin"]} | '
                     f'{m["gold_eligible_ties"]} | {m["tie_wins"]} | {m["worst_case_accuracy_pct"]:.2f} | '
                     f'{m["best_case_accuracy_pct"]:.2f} |')
    lines += ['', '差额等于得票最高的正确答案的质量减得票最高的错误答案的质量。没有有效答案的题不能计为平票取胜。', '',
              '权重内及权重间为固定专家集的题级方差分解。跨权重协方差以题目为共享变量，是独立同题采样边际化后的协方差；共同题目难度会贡献该项。'
              '温采样单专家仅一票时，两个潜在方差分量不可辨识。贪心以确定性解码处理。置信区间及有限样本修正见 JSON。'
              '对均匀正确票比例，其方差可由解码项、同权重题目项和跨权重题目项重组。这个分解针对正确票比例，最终投票精度还取决于错误票在各答案间如何分配。', '',
              '| 温采样臂 | 双端点均错 | 温采样翻对 | 匹配专家释放正确票 | 对 Base 错答分散双指标成立 | 对贪心双指标成立 | Δ Base 1×20 pp [95% CI] | Δ 贪心 20×1 pp [95% CI] |',
              '|---|---:|---:|---:|---:|---:|---|---|']
    for name, result in data['separation'].items():
        core = result['core']
        def delta(label):
            interval = result[label]['paired_bootstrap_95_pp']
            diff = result[label]['accuracy_delta_pp']
            return f'{diff:+.2f} [{interval[0]:+.2f}, {interval[1]:+.2f}]'
        lines.append(f'| {name} | {result["all_double_failure"]["n"]} | {core["n"]} | {core["any_matched_expert_release"]} | '
                     f'{core["dispersion"]["base"]["both_lower_top_wrong_mass_and_higher_entropy"]} | '
                     f'{core["dispersion"]["greedy"]["both_lower_top_wrong_mass_and_higher_entropy"]} | '
                     f'{delta("paired_accuracy_vs_base")} | {delta("paired_accuracy_vs_greedy")} |')
    return '\n'.join(lines+['', '错答双指标同时要求最高频错误答案占全部票数比例下降、有效错答熵上升。只在两臂都有有效错答时判定。'
                            '释放指同一专家的贪心票错，至少一张温采样票正确。完整逐题矩阵保存正确票数与同名单对应结果，'
                            '有限生成票不能识别潜在序列概率排名。', ''])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parent/'gpu_runs')
    p.add_argument('--watch', type=float)
    args = p.parse_args()
    sprint = args.root/'method_sprint'
    f, d = sprint/'a6000/factorial_seed2861_independent', sprint/'a6000/dual_axis'
    output = sprint/'joint_parameter_token_analysis.json'
    signature = None
    with output.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            receipts = tuple(sorted((str(path), path.stat().st_size) for fold in (f, d) for path in (fold/'test').glob('*.json')))
            if receipts != signature:
                data = analyze(args.root/'formal_seed2861', f, d)
                atomic_json(output, data)
                temp = output.with_suffix('.md.tmp')
                temp.write_text(markdown(data))
                temp.replace(output.with_suffix('.md'))
                signature = receipts
                print(f'{data["updated_utc"]} factorial={len(data["factorial"])} dual={len(data["dual"])} '
                      f'separation_cases={len(data["separation"])}', flush=True)
                if data['complete']:
                    break
            if args.watch is None:
                break
            time.sleep(args.watch)


if __name__ == '__main__':
    main()
