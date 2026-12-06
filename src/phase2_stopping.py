#!/usr/bin/env python3
"""Dev-locked Adaptive-Consistency and ESC on formal Countdown ballots."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
from math import comb
from pathlib import Path
import time

from formal_discovery import Runtime, atomic_json, digest, read_json
from formal_serving import _latency_quantile


REFERENCES = {
    'ac_beta': 'https://aclanthology.org/2023.emnlp-main.761/',
    'esc': 'https://proceedings.iclr.cc/paper_files/paper/2024/hash/3fe2a777282299ecb4f9e7ebb531f0ab-Abstract-Conference.html',
}
PAPER_DEFAULTS = {'ac_beta': (.95, 1), 'esc': (5, 5)}


def _winner(rows):
    votes = Counter(row['answer'] for row in rows if row['answer'] not in ('', None))
    return votes.most_common(1)[0][0] if votes else ''


@lru_cache(maxsize=2048)
def _beta_confidence(top, second):
    # P[Beta(top+1, second+1) > 1/2], binomial CDF identity for integer counts.
    n = top + second + 1
    return sum(comb(n, j) for j in range(top + 1)) / (2 ** n)


@dataclass(frozen=True)
class Policy:
    name: str
    threshold: float
    block: int

    def resolve(self, prefix, cap):
        if self.name == 'esc' and len(prefix) % self.block == 0:
            window = prefix[-self.block:]
            value = window[0]['answer']
            if value not in ('', None) and all(row['answer'] == value for row in window):
                return value
        if self.name == 'ac_beta':
            valid = Counter(row['answer'] for row in prefix if row['answer'] not in ('', None))
            leading = valid.most_common(2)
            if leading and _beta_confidence(leading[0][1], leading[1][1] if len(leading) > 1 else 0) > self.threshold:
                return leading[0][0]
        return _winner(prefix) if len(prefix) >= cap else None


def complete_ballots(ledger, k):
    if ledger['k'] != k:
        raise ValueError(f'Expected a K={k} ledger')
    rows = {row['q']: {} for row in ledger['questions']}
    if len(rows) != len(ledger['questions']) or set(rows) != set(range(len(rows))) or not rows:
        raise ValueError('Expected nonempty contiguous question IDs')
    for row in ledger['decoded_rows'] + ledger.get('vote_identity', {}).get('audit_rows', []):
        slot, q = int(row['member']), int(row['q'])
        if q not in rows or slot in rows[q]:
            raise ValueError(f'Invalid or duplicate ballot ({q},{slot})')
        rows[q][slot] = row
    if any(set(group) != set(range(k)) for group in rows.values()):
        raise ValueError('Incomplete fixed-K ballot streams')
    return [[rows[q][slot] for slot in range(k)] for q in range(len(rows))]


def _question(q, answer, observed, full):
    chosen = next((row for row in observed if row['answer'] == answer and answer not in ('', None)), None)
    full_answer = _winner(full)
    full_vote = next((row for row in full if row['answer'] == full_answer and full_answer not in ('', None)), None)
    return {'q': q, 'answer': answer, 'correct': bool(chosen and chosen['correct']),
            'full_answer': full_answer, 'full_correct': bool(full_vote and full_vote['correct']), 'calls': len(observed),
            'generated_tokens': sum(row['tokens'] for row in observed),
            'prompt_tokens': sum(row['prompt_tokens'] for row in observed)}


def _summary(questions):
    n = len(questions)
    accuracy_pct = 100 * sum(r['correct'] for r in questions) / n
    full_accuracy_pct = 100 * sum(r['full_correct'] for r in questions) / n
    return {
        'questions': questions, 'accuracy_pct': accuracy_pct, 'full_accuracy_pct': full_accuracy_pct,
        'accuracy_delta_vs_full_pp': accuracy_pct - full_accuracy_pct,
        'mean_calls': sum(r['calls'] for r in questions) / n,
        'generated_tokens': sum(r['generated_tokens'] for r in questions),
        'prompt_tokens': sum(r['prompt_tokens'] for r in questions),
        'answer_disagreements_vs_full': sum(r['answer'] != r['full_answer'] for r in questions),
    }


def replay(ballots, policy):
    questions = []
    for q, full in enumerate(ballots):
        k = len(full)
        for end in range(policy.block, k + policy.block, policy.block):
            prefix = full[:end]
            decision = policy.resolve(prefix, k)
            if decision is not None:
                questions.append(_question(q, decision, prefix, full))
                break
    return _summary(questions)


def calibration(dev, margin_pp):
    k = len(dev[0])
    baseline = replay(dev, Policy('full', 1, k))['accuracy_pct']
    options = {
        'ac_beta': [Policy('ac_beta', tau, 1) for tau in (.8, .85, .9, .95, .975, .99)] + [Policy('ac_beta', 1., k)],
        # ESC primary rule uses whole windows at the formal K caps.
        'esc': [Policy('esc', width, width) for width in sorted({w for w in (2, 5, 10, k) if k % w == 0})],
    }
    output = {}
    for name, policies in options.items():
        grid = []
        for policy in policies:
            result = replay(dev, policy)
            result.pop('questions')
            grid.append({'policy': asdict(policy), 'dev': result})
        eligible = [r for r in grid if r['dev']['accuracy_pct'] >= baseline - margin_pp - 1e-9]
        chosen = min(eligible, key=lambda r: (r['dev']['generated_tokens'], -r['dev']['accuracy_pct'], -r['policy']['block'],
                                             r['policy']['threshold']))
        output[name] = chosen | {'grid': grid, 'full_dev_accuracy_pct': baseline}
    return output


def _generate(runtime, assignments, temp):
    rows = runtime.generate('test', assignments, temperature=temp, stream=2)
    if Counter((r['member'], r['q']) for r in rows) != Counter(assignments):
        raise ValueError('Live ballot identities differ from submitted requests')
    return rows


def online(runtime, k, temp, ingress, policy):
    count = len(runtime.split['test'])
    observed = [[] for _ in range(count)]
    decisions = {}
    latencies = {}
    online_seconds = 0.0
    for left in range(0, count, ingress):
        indices = list(range(left, min(left + ingress, count)))
        active = dict.fromkeys(indices)
        start = time.perf_counter()
        for slot in range(0, k, policy.block):
            requests = [(i, q) for i in range(slot, min(slot + policy.block, k)) for q in active]
            for row in _generate(runtime, requests, temp):
                observed[row['q']].append(row)
            for q in list(active):
                observed[q].sort(key=lambda row: row['member'])
                answer = policy.resolve(observed[q], k)
                if answer is not None:
                    decisions[q] = answer
                    latencies[q] = time.perf_counter() - start
                    del active[q]
            if not active:
                break
        online_seconds += time.perf_counter() - start
    fills = [[] for _ in range(count)]
    audit_start = time.perf_counter()
    for left in range(0, count, ingress):
        requests = [(slot, q) for q in range(left, min(left + ingress, count))
                    for slot in range(len(observed[q]), k)]
        if requests:
            for row in _generate(runtime, requests, temp):
                fills[row['q']].append(row)
    audit_seconds = time.perf_counter() - audit_start
    full = [rows + sorted(tail, key=lambda row: row['member']) for rows, tail in zip(observed, fills)]
    questions = [_question(q, decisions[q], observed[q], full[q]) | {'decision_s': latencies[q]} for q in range(count)]
    finished = _summary(questions)
    return {'policy': asdict(policy), 'temperature': temp, 'k': k,
            'online': finished | {'allocated_gpu_s': online_seconds,
                                  'latency_p50_s': _latency_quantile(latencies.values(), .50),
                                  'latency_p95_s': _latency_quantile(latencies.values(), .95)},
            'audit': {'omitted_calls': sum(map(len, fills)), 'allocated_gpu_s': audit_seconds,
                      'generated_tokens': sum(r['tokens'] for group in fills for r in group),
                      'answer_disagreements_vs_full': finished['answer_disagreements_vs_full'],
                      'rows': [r for group in fills for r in group]},
            'online_ballots': [r for group in observed for r in group]}


def run(args):
    if args.margin_pp < 0 or args.ingress < 1:
        raise ValueError('Invalid dev tolerance or ingress size')
    serving = args.run_dir / 'serving'
    tuned = read_json(serving / 'calibration.json')
    split_path = args.run_dir / 'split.json'
    split = read_json(split_path)
    settings = read_json(serving / 'settings.json')
    if settings['split_sha256'] != digest(split_path):
        raise ValueError('Split differs from the frozen formal serving contract')
    key = 'base_k{k}_{variant}'
    args.out.mkdir(parents=True, exist_ok=True)
    runtime = None
    for k in args.k:
        temp = float(tuned[str(k)]['selected_temperature'])
        dev_path = serving / f'calibration_k{k}_t{temp:g}.json'
        dev_ledger = read_json(dev_path)
        dev = complete_ballots(dev_ledger, k)
        if len(dev) != len(split['dev']) or dev_ledger['temperature'] != temp:
            raise ValueError('Unexpected formal dev calibration ledger')
        frozen = calibration(dev, args.margin_pp)
        manifest = {'k': k, 'dev_sha256': digest(dev_path), 'split_sha256': digest(split_path),
                    'dev_margin_pp': args.margin_pp, 'frozen_on_dev': frozen, 'references': REFERENCES}
        manifest['runner_sha256'] = digest(__file__)
        manifest['formal_serving_settings_sha256'] = digest(serving / 'settings.json')
        policy_path = args.out / f'policy_k{k}.json'
        if policy_path.exists() and read_json(policy_path) != manifest:
            raise ValueError('A different policy is already frozen in this output directory')
        atomic_json(policy_path, manifest)
        for variant in ('batched', 'exact'):
            src = serving / f'{key.format(k=k, variant=variant)}.json'
            if not src.exists():
                continue
            test = complete_ballots(read_json(src), k)
            if len(test) != len(split['test']):
                raise ValueError('Locked test size differs from the frozen split')
            atomic_json(args.out / f'replay_k{k}_{variant}.json', {'test_ballots_sha256': digest(src),
                        'policy_sha256': digest(policy_path), 'time_model': 'offline counts only',
                        'results': {name: replay(test, Policy(**row['policy'])) for name, row in frozen.items()},
                        'paper_default_parameters': {name: replay(test, Policy(name, tau, block))
                                                     for name, (tau, block) in PAPER_DEFAULTS.items()}})
        if args.online:
            if runtime is None:
                contract = read_json(args.run_dir / 'contract.json')
                config = contract | {key: settings[key] for key in ('gpu_util', 'max_num_seqs', 'max_num_batched_tokens')}
                runtime = Runtime(config, split)
                atomic_json(args.out / f'engine_setup_{time.time_ns()}.json', {'allocated_gpu_s': runtime.setup_s})
            for name, value in frozen.items():
                target = args.out / f'online_k{k}_{name}.json'
                if target.exists():
                    previous = read_json(target)
                    if previous['policy_sha256'] != digest(policy_path) or previous['ingress'] != args.ingress:
                        raise ValueError('Online record belongs to a different frozen policy')
                    continue
                result = online(runtime, k, temp, args.ingress, Policy(**value['policy']))
                atomic_json(target, result | {'policy_sha256': digest(policy_path), 'ingress': args.ingress})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--k', nargs='+', type=int, choices=[10, 50], default=[10, 50])
    parser.add_argument('--margin-pp', type=float, default=1.)
    parser.add_argument('--ingress', type=int, default=16)
    parser.add_argument('--online', action='store_true')
    run(parser.parse_args())
