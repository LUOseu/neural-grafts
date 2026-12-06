#!/usr/bin/env python3
"""Replay first publicly verifiable Countdown solution on frozen full ballot streams."""

import argparse
from pathlib import Path
import sys

import numpy as np

from blackbox_archive import HANDLER, ballot_matrix
from blackbox_factorial import BASE, paired, replay, rng_slot, ticket_path
from formal_discovery import atomic_json, digest, read_json


def verify_first(attempts, questions, predicate):
    ordered = list(range(len(questions)))
    if not attempts or not all([row['q'] for row in ballot] == ordered for ballot in attempts):
        raise ValueError('Expected a complete ordered locked panel on every ballot')
    estimates = []
    for q, (problem, rows) in enumerate(zip(questions, zip(*attempts))):
        visible = {field: problem[field] for field in ('target', 'numbers')}
        flags = [predicate(row['answer'], visible) for row in rows]
        # The archived correctness column is only checked, never used for a decision.
        if flags != [row['correct'] for row in rows]:
            raise ValueError(f'Public verification disagrees with frozen judge on question {q}')
        first = next((i for i, passed in enumerate(flags) if passed), None)
        k = len(rows) if first is None else first + 1
        full_valid_answers = [row['answer'] for row, passed in zip(rows, flags) if passed]
        full_winner = full_valid_answers[0] if full_valid_answers else None
        estimates.append({'q': q, 'source_row_id': problem['source_row_id'], 'calls': k,
                          'prefix_tokens': sum(row['tokens'] for row in rows[:k]),
                          'full_tokens': sum(row['tokens'] for row in rows),
                          'winner_correct': first is not None,
                          'winning_answer': rows[first]['answer'] if first is not None else None,
                          'full_verified_winner': full_winner, 'verified_votes': len(full_valid_answers)})
    return {'accuracy_pct': float(100*np.mean([row['winner_correct'] for row in estimates])),
            'correct': sum(row['winner_correct'] for row in estimates), 'questions': len(estimates),
            'max_calls': len(attempts), 'mean_calls': float(np.mean([row['calls'] for row in estimates])),
            'generated_tokens': sum(row['prefix_tokens'] for row in estimates),
            'full_generated_tokens': sum(row['full_tokens'] for row in estimates),
            'zero_flips_vs_complete_verify_first': sum(row['winning_answer'] != row['full_verified_winner']
                                                       for row in estimates),
            'by_question': estimates}


def analyze(root):
    formal = root/'formal_seed2861'
    seed2 = root/'phase23/qwen7b_countdown_seed2'
    factorial = root/'method_sprint/a6000/factorial_seed2861_independent'
    split = read_json(formal/'split.json')
    questions = split['test']
    judge_sha = digest(HANDLER)
    sys.path.insert(0, str(HANDLER.parents[1]))
    from data_handlers.countdown import CountdownHandler
    judge = CountdownHandler()
    def audited(attempts, wins):
        result = verify_first(attempts, questions, judge.is_voted_answer_correct)
        verify_wins = [row['winner_correct'] for row in result['by_question']]
        return result | {'versus_same_stream_plurality': paired(verify_wins, wins)}

    sources = {}
    for label, run in (('base_k50_seed2861', formal), ('base_k50_seed2', seed2)):
        claim = read_json(run/'contract.json')
        path = run/'serving/base_k50_batched.json'
        if claim['handler_sha256'] != judge_sha or read_json(run/'split.json')['test'] != questions:
            raise ValueError(f'Frozen judge or panel mismatch for {run}')
        receipt = read_json(path)
        sources[label] = audited(ballot_matrix(receipt, len(questions)), [row['correct'] for row in receipt['questions']])
        sources[label]['source_sha256'] = digest(path)

    marker_path = factorial/'contract.json'
    marker = read_json(marker_path)
    if marker['split_sha256'] != digest(formal/'split.json'):
        raise ValueError('Factorial has a different frozen test split')
    arm = next(arm for arm in marker['rules'] if arm['name'] == 'base_1x20')
    keys = [(i, draw, arm['temperature']) for i, draw in arm['tickets']]
    if any(i != BASE for i, _, _ in keys) or len(keys) != 20:
        raise ValueError('Require frozen-base 20-call stream')
    paths = {key: ticket_path(factorial, 'test', *key) for key in keys}
    cache = {key: read_json(path)['rows'] for key, path in paths.items()}
    if not all(row['member'] == rng_slot(*key[:2]) for key in keys for row in cache[key]):
        raise ValueError('Invalid Base 1x20 sampling identities')
    plurality = replay(arm, cache, len(questions))['winner_correct']
    sources['factorial_base_1x20'] = audited([cache[k] for k in keys], plurality)
    sources['factorial_base_1x20']['source_sha256'] = {path.name: digest(path) for path in paths.values()}

    archived_reference = read_json(formal/'serving/base_k50_batched.json')['questions']
    for result in sources.values():
        result['versus_archived_base_k50_seed2861_plurality'] = paired(
            [row['winner_correct'] for row in result['by_question']], [row['correct'] for row in archived_reference])
    return {'task': 'countdown', 'results': sources, 'split_sha256': digest(formal/'split.json'),
            'judge_sha256': judge_sha, 'decision_input': 'Prompt-visible target and frozen-judge-normalized answer.',
            'archives': 'Numeric answers were already filtered for formula legality and number multiset at generation time. Blank votes are rejected; original formula text is optional in these archives.',
            'scope': 'Prefix replay, serial one vote at a time. Token and call counts are exact for frozen ballots; GPU-s and live latency were not measured.',
            'label_access': 'No external answer labels, learned weights, or support data. Official correctness fields only audited agreement.',
            'null_cases': 'The verifier can abstain when no emitted formula passes. The complete verifier chooses the first pass in the same fixed order.'}


def markdown(record):
    lines = ['# Countdown 公开约束验证对照', '',
             '题目已公开目标数和可用数字。原判票器先校验公式与数字使用，再比较计算所得数值与目标。'
             '此处重放按原始顺序返回首个通过验证的公式。判定只读取公开目标数和已筛过合法性的票，'
             '存档正确标记仅用于逐票审计。', '',
             '| 票箱 | 验证精度 | 平均调用 | 前缀 / 全量生成 tokens | 相对同票箱多数投票，pp [95% CI] |',
             '|---|---:|---:|---:|---|']
    for name, row in record['results'].items():
        delta = row['versus_same_stream_plurality']
        low, high = delta['paired_bootstrap_95_pp']
        lines.append(f'| {name} | {row["accuracy_pct"]:.2f}% ({row["correct"]}/{row["questions"]}) | '
                     f'{row["mean_calls"]:.2f} | {row["generated_tokens"]:,} / {row["full_generated_tokens"]:,} | '
                     f'{delta["accuracy_delta_pp"]:+.2f} [{low:+.2f}, {high:+.2f}] |')
    lines.extend(['', '调用和 token 来自固定票箱的串行前缀重放。真实 GPU 时间与在线延迟未测。'
                  '该对照适用于有公开验证条件的 Countdown，GSM8K 的参考答案在测试时不可见。', ''])
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path(__file__).resolve().parent/'gpu_runs'
    parser.add_argument('--root', type=Path, default=base)
    parser.add_argument('--out', type=Path, default=base/'method_sprint/countdown_verify_first.json')
    args = parser.parse_args()
    result = analyze(args.root)
    atomic_json(args.out, result)
    args.out.with_suffix('.md').write_text(markdown(result))


if __name__ == '__main__':
    main()
