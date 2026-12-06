#!/usr/bin/env python3
"""Audit complete raw-trace groups captured by the BKS probe and A6000 factorial."""

import argparse
from pathlib import Path

import numpy as np

from blackbox_archive import raw_trace_diagnostics, vote_observables
from formal_discovery import atomic_json, digest, read_json
from formal_serving import weighted_winner


def raw_arm(ballots, items, cap, tokenizer):
    qids = list(range(len(items)))
    if not all([row['q'] for row in member] == qids for member in ballots):
        raise ValueError('The raw trajectory panel is incomplete or out of order')
    order = range(len(ballots))
    replay = vote_observables(ballots, cap, lambda labels: weighted_winner(labels, [1] * len(order), order))
    return raw_trace_diagnostics(ballots, items, tokenizer) | {'observable_votes': replay}


def probe(directory, split, split_hash, tokenizer):
    config_path = directory / 'settings.json'
    if not config_path.is_file():
        return {'status': 'PENDING'}
    config = read_json(config_path)
    if config['source_split_sha256'] != split_hash:
        raise ValueError('Probe and requested split hash differ')
    items = split[config['split']]
    result = {'settings_sha256': digest(config_path), 'panel': config['split'],
              'evidence_scope': 'Exploratory rank-8 probe. Expert shortlist selected on Stage-1 support only.', 'arms': {}}
    for name, spec in config['arms'].items():
        paths = [[directory / name / f'part{part}' / f'{slot:02d}.json' for part in range(len(config['question_shards']))]
                 for slot in range(len(spec['members']))]
        expected = sum(map(len, paths))
        available = sum(path.is_file() for slot in paths for path in slot)
        arm = {'status': 'PENDING', 'received_shard_receipts': available, 'expected_shard_receipts': expected}
        if available == expected:
            ballots = []
            source = {}
            for slot, parts in enumerate(paths):
                rows = []
                for i, path in enumerate(parts):
                    entry = read_json(path)
                    if (entry['arm'] != name or entry['slot'] != slot or entry['temperature'] != spec['temperature']
                            or entry['descriptor'] != spec['members'][slot]
                            or [row['q'] for row in entry['rows']] != config['question_shards'][i]):
                        raise ValueError(f'Probe receipt differs from the frozen settings at {path}')
                    source[str(path.relative_to(directory))] = digest(path)
                    rows.extend(entry['rows'])
                ballots.append(sorted(rows, key=lambda row: row['q']))
            arm |= raw_arm(ballots, items, config['max_tokens'], tokenizer) | {'inputs_sha256': source}
        result['arms'][name] = arm
    return result | {'status': 'COMPLETE' if all(arm['status'] == 'COMPLETE' for arm in result['arms'].values()) else 'PARTIAL'}


def factorial(directory, split, split_hash, cap, tokenizer, panel):
    from blackbox_factorial import ticket_path

    marker = directory / 'contract.json'
    if not marker.is_file():
        return {'status': 'PENDING'}
    cfg = read_json(marker)
    if cfg['split_sha256'] != split_hash:
        raise ValueError('Factorial and requested split hash differ')
    rules = {rule['name']: rule for rule in cfg['rules']}
    temp = rules['base_1x20']['temperature']
    greedy = rules['tandem_20x1_greedy']['tickets']
    tandem_sample = rules['tandem_20x1']['tickets']
    # Match member count per pairwise comparison and run inference at explicit temperatures.
    variants = {'base_20x_tmatched': (rules['base_1x20']['tickets'], temp),
                'tandem_20x_greedy': (greedy, 0.), 'tandem_20x_tmatched': (tandem_sample, temp)}
    result = {'settings_sha256': digest(marker), 'panel': panel, 'arms': {}}
    for name, (tickets, temperature) in variants.items():
        paths = [ticket_path(directory, panel, i, draw, temperature) for i, draw in tickets]
        available = sum(path.is_file() for path in paths)
        arm = {'status': 'PENDING', 'received_tickets': available, 'expected_tickets': len(paths), 'temperature': temperature}
        if available == len(paths):
            ballots = [read_json(path)['rows'] for path in paths]
            arm |= raw_arm(ballots, split[panel], cap, tokenizer) | {
                'inputs_sha256': {str(path.relative_to(directory)): digest(path) for path in paths}}
        result['arms'][name] = arm
    return result | {'status': 'COMPLETE' if all(arm['status'] == 'COMPLETE' for arm in result['arms'].values()) else 'PARTIAL'}


def paired_summary(values, seed=2861):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {'n': 0, 'difference': None, 'bootstrap_95': None}
    samples = np.random.default_rng(seed).choice(values, size=(4000, len(values)), replace=True).mean(axis=1)
    return {'n': len(values), 'difference': float(values.mean()), 'bootstrap_95': np.quantile(samples, [.025, .975]).tolist()}


def comparison(reference, method):
    if reference.get('status') != 'COMPLETE' or method.get('status') != 'COMPLETE':
        return {'status': 'PENDING'}
    first = reference['by_question_mean_first_differing_token']
    second = method['by_question_mean_first_differing_token']
    if len(first) != len(second):
        raise ValueError('Token divergence requires the same questions in both arms')
    forks = paired_summary([b - a for a, b in zip(first, second) if a is not None and b is not None])
    moves_base, moves_method = (a['first_arithmetic_move_proxy']['by_question'] for a in (reference, method))
    moves = paired_summary([100 * (b['different_move'] / b['both_observed'] - a['different_move'] / a['both_observed'])
                            for a, b in zip(moves_base, moves_method) if a['both_observed'] and b['both_observed']])
    old, new = (np.asarray(arm['observable_votes']['per_question']['winner_correct'], dtype=int) for arm in (reference, method))
    quality = paired_summary(100 * (new - old))
    return {'status': 'COMPLETE', 'questions_with_divergence_in_both_arms': forks['n'],
            'paired_qavg_first_fork_method_minus_base': forks['difference'], 'paired_question_bootstrap_95': forks['bootstrap_95'],
            'paired_qavg_move_disagreement_method_minus_base_pp': moves['difference'],
            'paired_move_disagreement_bootstrap_95_pp': moves['bootstrap_95'],
            'questions_with_arithmetic_move_pairs_in_both_arms': moves['n'], 'paired_accuracy_delta_pp': quality,
            'conditioning': 'Question-level bootstrap, retaining pairs within questions. Each contrast requires its observable on both arms.'}


def markdown(data):
    lines = ['# Countdown 原始轨迹对照', '', 'BKS 为同一组 64 道 dev 题上的 rank-8 探针，A6000 为冻结 Stage-3 专家池的因子实验。'
             '行内统计使用完整匹配的题与票。`<think>` token 数使用原始 token 边界与闭合标签的重叠，并要求 token 解码与存档文本一致。'
             '分叉位置使用原始生成 token IDs，从零开始计数。', '',
             '| 来源 | 臂 | 状态 | 精度 / 覆盖 % | 同答错误对 % | 答案熵 bits | 分叉中位数 | `<think>` token 中位数 | 错误达到上限 / 周期尾部 | 非法数字组合 |',
             '|---|---|---|---|---:|---:|---:|---:|---|---:|']
    panels = {'BKS dev': data['probe'], **{f'A6000 {panel}': result for panel, result in data['factorial'].items()}}
    for panel, result in panels.items():
        for name, arm in result.get('arms', {}).items():
            if arm['status'] != 'COMPLETE':
                lines.append(f'| {panel} | `{name}` | {arm["status"]} | | | | | | | |')
                continue
            votes, classes = arm['observable_votes'], arm['raw_error_categories']
            agreement = votes['wrong_valid_pair_answer_agreement']
            values = (panel, f'`{name}`', arm['status'], f'{votes["accuracy_pct"]:.2f} / {votes["coverage_pct"]:.2f}',
                      f'{100 * agreement:.2f}' if agreement is not None else '—', f'{votes["answer_entropy_all_mean_bits"]:.3f}',
                      arm['generated_pair_first_differing_token_zero_based']['p50'], arm['closed_think_body_observed_tokens']['p50'],
                      f'{classes.get("length_stopped", 0)} / {arm["length_stopped_with_periodic_tail"]}',
                      classes.get('illegal_number_multiset', 0))
            lines.append('| ' + ' | '.join(map(str, values)) + ' |')
    lines += ['', '## 成对机制对照', '',
              '| 对照 | 首个不同 token 逐题平均差 [95% 区间] | 首个算式不同率逐题差 pp [95% 区间] |',
              '|---|---|---|']
    for label, comparison in data['probe']['comparisons'].items():
        if comparison['status'] != 'COMPLETE':
            lines.append(f'| `{label}` | PENDING | PENDING |')
            continue
        avg = comparison['paired_qavg_first_fork_method_minus_base']
        first = comparison['paired_question_bootstrap_95']
        move_delta = comparison['paired_qavg_move_disagreement_method_minus_base_pp']
        move = comparison['paired_move_disagreement_bootstrap_95_pp']
        lines.append(f'| `{label}` | {avg:+.2f} [{first[0]:+.2f}, {first[1]:+.2f}] | '
                     f'{move_delta:+.2f} [{move[0]:+.2f}, {move[1]:+.2f}] |')
    lines += ['', '两类区间都以题为重采样单位，每题内的票对一起保留。首个算式使用第一个字面数字-运算符-数字-等号的匹配。'
              '首个不同 token 可能只是措辞变化。周期尾部是长度截断票上固定定义的代理量。'
              '合法表达式没有达到目标时，最终输出无法区分搜索失败和中间心算错误。', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--probe', type=Path, required=True)
    parser.add_argument('--factorial', type=Path, required=True)
    parser.add_argument('--tokenizer', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    tokenizer = None
    if args.tokenizer is not None:
        from raw_blackbox_analysis import TokenSpans
        tokenizer = TokenSpans(read_json(args.tokenizer))
    split_path = args.source / 'split.json'
    split, split_hash = read_json(split_path), digest(split_path)
    cap = read_json(args.source / 'contract.json')['max_tokens']
    result = {'split_sha256': split_hash, 'tokenizer_sha256': digest(args.tokenizer) if tokenizer else None,
              'probe': probe(args.probe, split, split_hash, tokenizer),
              'factorial': {panel: factorial(args.factorial, split, split_hash, cap, tokenizer, panel)
                            for panel in ('dev', 'test')}}
    probe_arms = result['probe'].get('arms', {})
    result['probe']['comparisons'] = {f'{m}_vs_{b}': comparison(probe_arms.get(b, {}), probe_arms.get(m, {}))
                                     for b in ('base_t03', 'base_t07') for m in ('lora_t0', 'lora_t03')}
    for panel in result['factorial'].values():
        arms = panel.get('arms', {})
        panel['comparisons'] = {m: comparison(arms.get('base_20x_tmatched', {}), arms.get(m, {}))
                                for m in ('tandem_20x_greedy', 'tandem_20x_tmatched')}
    atomic_json(args.out, result)
    args.out.with_suffix('.md').write_text(markdown(result))


if __name__ == '__main__':
    main()
