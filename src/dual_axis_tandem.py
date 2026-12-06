#!/usr/bin/env python3
"""Dev-select compact sampled committees from a frozen Stage-3 pool."""

import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path
import time

import numpy as np

from formal_discovery import Runtime, atomic_json, digest, read_json
from formal_lora_serving import evaluate_mixed
from formal_serving import Arm, _certified_answer, compare, evaluate, weighted_winner
from weighted_vote_replay import TANDEM_LAMBDA, tandem_order

TEMPERATURES = (0., .3, .5, .7)
WEIGHTS = {'uniform': (0., 0.), 'mild': (.25, 4.), 'softmax': (.5, 16.)}


def weights_from_support(scores, kind):
    scores = np.asarray(scores, dtype=float)
    eta, tau = WEIGHTS[kind]
    blend = np.exp(tau * (scores - scores.max()))
    mass = 1_000_000 * ((1 - eta) / len(scores) + eta * blend / blend.sum())
    weights = mass.astype(np.int64)
    remainder = 1_000_000 - weights.sum()
    weights[np.argsort(-(mass - weights), kind='stable')[:remainder]] += 1
    if np.any(weights < 1) or weights.sum() != 1_000_000:
        raise ValueError('The schedule requires strictly positive integer vote mass')
    return weights.tolist()


def grid(pool):
    correctness = np.asarray([row['correct'] for row in pool], dtype=bool)
    rank = {
        ('tandem', count): sorted(tandem_order(correctness, count).tolist()) for count in (8, 10, 16, 20)
    } | {('top', count): list(range(count)) for count in (16, 20)}
    for (group, n), roster in rank.items():
        repeats = (2,) if n == 8 else (1, 2) if (group, n) == ('tandem', 10) else (1,)
        for repeat in repeats:
            for temperature in (.5,) if repeat == 2 else TEMPERATURES:
                for kind in WEIGHTS:
                    tickets = [(candidate, draw) for candidate in roster for draw in range(repeat)]
                    weights = weights_from_support([correctness[candidate].mean() for candidate, _ in tickets], kind)
                    order = sorted(range(len(weights)), key=lambda slot: -weights[slot])
                    priority = [order.index(slot) for slot in range(len(order))]
                    yield {'family': 'repeated' if repeat == 2 else group, 'roster': group, 'experts': n,
                           'repeats': repeat, 'temperature': temperature, 'weight_rule': kind, 'priority': priority,
                           'weights': [weights[i] for i in order], 'tickets': [tickets[i] for i in order]}


def stable_slot(ticket):
    candidate, draw = ticket
    return candidate * 2 + draw


def replay(policy, cache, waves=None):
    ballots = [cache[(tuple(ticket), policy['temperature'])] for ticket in policy['tickets']]
    mass = policy['weights']
    k = len(mass)
    waves = waves or (1,) * k
    wins = coverage = used = tokens = flips = first_wave_stops = 0
    for rows in zip(*ballots):
        answers = {slot: row['answer'] for slot, row in enumerate(rows)}
        winner = weighted_winner(answers, mass, policy['priority'])
        wins += any(row['correct'] and row['answer'] == winner for row in rows)
        coverage += any(row['correct'] for row in rows)
        tally, pending, left = Counter(), sum(mass), 0
        for wave, width in enumerate(waves):
            right = min(k, left + width)
            for slot in range(left, right):
                ans = answers[slot]
                if ans not in ('', None):
                    tally[ans] += mass[slot]
                pending -= mass[slot]
                tokens += rows[slot]['tokens']
            pick = _certified_answer(tally, pending)
            if pick is not None or right == k:
                flips += (winner != pick) if pick is not None else False
                first_wave_stops += wave == 0
                used += right
                break
            left = right
    n = len(ballots[0])
    return {'questions': n, 'accuracy_pct': wins * 100 / n, 'coverage_pct': coverage * 100 / n,
            'aggregation_loss_pp': (coverage - wins) * 100 / n, 'mean_calls': used / n,
            'replay_generated_tokens': tokens, 'weight_max_share': max(mass) / sum(mass), 'exact_flips': flips,
            'first_wave_stop_pct': first_wave_stops * 100 / n}


def dev_cache(runtime, out, pool, policies, split):
    wanted = sorted({(tuple(ticket), policy['temperature']) for policy in policies for ticket in policy['tickets']})
    cache = {}
    for (index, draw), temp in wanted:
        path = out / 'dev' / f'candidate{index}_draw{draw}_t{temp:g}.json'
        descriptor = pool[index]['seed'], pool[index]['sigma']
        assignments = [(stable_slot((index, draw)), q) for q in range(len(split['dev']))]
        if not path.exists():
            start = time.perf_counter()
            rows = runtime.generate('dev', assignments, temperature=temp, perturbation=descriptor, stream=21)
            atomic_json(path, {'rows': rows, 'allocated_gpu_s': time.perf_counter() - start})
            print(path.stem, flush=True)
        rows = read_json(path)['rows']
        if [(r['member'], r['q']) for r in rows] != assignments:
            raise ValueError('Misaligned dev ballot checkpoint')
        cache[((index, draw), temp)] = rows
    return cache


class StableRuntime:
    """Use the same RNG ticket for an expert/draw across policy orderings."""

    def __init__(self, runtime, policy):
        self.runtime, self.split = runtime, runtime.split
        self.ids = [stable_slot(ticket) for ticket in policy['tickets']]
        self.positions = {slot: i for i, slot in enumerate(self.ids)}

    def generate(self, panel, assignments, **kwargs):
        tickets = [(self.ids[slot], q) for slot, q in assignments]
        rows = self.runtime.generate(panel, tickets, **kwargs)
        return [row | {'member': self.positions[row['member']]} for row in rows]

    def generate_mixed(self, panel, requests, **kwargs):
        by_expert = {}
        for slot, q, descriptor in requests:
            by_expert.setdefault(descriptor, []).append((slot, q))
        return [row for descriptor, assignments in by_expert.items()
                for row in self.generate(panel, assignments, perturbation=descriptor, **kwargs)]


def make_arm(pool, policy, name):
    return Arm(name, tuple((pool[i]['seed'], pool[i]['sigma']) for i, _ in policy['tickets']),
               tuple(policy['weights']), tuple(policy['priority']), policy['temperature'], policy['repeats'],
               tuple(stable_slot(ticket) for ticket in policy['tickets']))


def full_summary(row):
    questions = row['questions']
    return {key: row[key] for key in ('accuracy_pct', 'mean_calls', 'allocated_one_gpu_s', 'generated_tokens',
                                     'latency_p50_s', 'latency_p95_s')} | {
        'coverage_pct': 100 * np.mean([q['full_answer_coverage'] for q in questions]),
        'aggregation_loss_pp': 100 * np.mean([q['full_aggregation_loss'] for q in questions]),
        'flips': row['vote_identity']['flips'], 'audit_gpu_s': row['vote_identity']['audit_seconds'],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    source, out = args.source.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(source, out)


def run(source, out):
    settings = read_json(source / 'serving/settings.json')
    split = read_json(source / 'split.json')
    split_hash = digest(source / 'split.json')
    if split_hash != settings['split_sha256'] or tuple(map(lambda name: len(split[name]), ('support', 'dev', 'test'))) != (120, 64, 256):
        raise ValueError('Expected the original frozen formal split')
    contract = read_json(source / 'contract.json')
    pool = read_json(source / 'discovery.json')['primary']['candidates']
    if len(pool) != 48 or settings['tandem_lambda'] != TANDEM_LAMBDA:
        raise ValueError('Expected the frozen 48 Stage-3 candidates and the original Tandem criterion')
    marker = {'split_sha256': split_hash, 'pool_sha256': digest(source / 'discovery.json'),
              'source_contract_sha256': digest(source / 'contract.json'), 'engine_settings_sha256': digest(source / 'serving/settings.json'),
              'program_sha256': digest(__file__), 'test_selection': 'best dev accuracy in each family, then tokens, calls and grid order',
              'extra_discovery_gpu_s': 0}
    if (out / 'contract.json').exists() and read_json(out / 'contract.json') != marker:
        raise ValueError('Existing receipts belong to a different experiment contract')
    atomic_json(out / 'contract.json', marker)
    policies = list(grid(pool))
    atomic_json(out / 'status.json', {'state': 'DEV', 'policies': len(policies)})
    engine = contract | {field: settings[field] for field in ('gpu_util', 'max_num_seqs', 'max_num_batched_tokens')}
    runtime = Runtime(engine, split)
    cached = dev_cache(runtime, out, pool, policies, split)
    dev_gpu_s = sum(read_json(p)['allocated_gpu_s'] for p in (out / 'dev').glob('*.json'))
    dev = []
    for policy in policies:
        wave = (2,) * (len(policy['tickets']) // 2) if policy['repeats'] == 2 else None
        dev.append(policy | replay(policy, cached, wave))
    atomic_json(out / 'dev_summary.json', {'allocated_gpu_s': dev_gpu_s, 'cached_candidate_decodes': len(cached), 'policies': dev})
    selected = {family: min((row for row in dev if row['family'] == family), key=lambda row: (
        -row['accuracy_pct'], row['replay_generated_tokens'], row['mean_calls'])) for family in ('tandem', 'repeated', 'top')}
    # JSON round-trip for stable equality even when the roster is represented by Python tuples.
    if (out / 'locked_selection.json').exists() and read_json(out / 'locked_selection.json') != json.loads(json.dumps(selected)):
        raise ValueError('Refusing to change the frozen selection after test may have started')
    atomic_json(out / 'locked_selection.json', selected)
    ingress = settings['ingress_batch']
    primary = ['base_k50_batched', *selected]
    base_temperature = read_json(source / 'serving/calibration.json')['50']['selected_temperature']
    base = Arm('base_k50_batched', (None,) * 50, (1,) * 50, tuple(range(50)), base_temperature, 0)
    original_search = read_json(source / 'discovery.json')['primary']['allocated_gpu_s']
    original_calibration = read_json(source / 'serving/calibration.json')['50']['allocated_gpu_s']
    final = {}
    for name in primary:
        atomic_json(out / 'status.json', {'state': 'TEST', 'arm': name})
        path = out / 'test' / f'{name}.json'
        if not path.exists():
            if name == base.name:
                receipt = evaluate(runtime, 'test', base, ingress, stream=2)
            else:
                policy = selected[name]
                arm = make_arm(pool, policy, name)
                timed = StableRuntime(runtime, policy)
                receipt = (evaluate_mixed(timed, 'test', arm, ingress, stream=22) if policy['repeats'] == 2 else
                           evaluate(timed, 'test', arm, ingress, stream=22, audit=True))
            atomic_json(path, receipt)
        final[name] = read_json(path)
        if name != base.name and (not final[name]['vote_identity']['checked'] or final[name]['vote_identity']['flips']):
            raise RuntimeError('Nonzero flip detected; raw receipts are retained')
        atomic_json(out / 'summary.json', {'selected': selected, 'same_device': True, 'dev_tuning_gpu_s': dev_gpu_s,
            'extra_discovery_gpu_s': 0, 'historical_search_gpu_s': original_search, 'per_arm': {key: full_summary(row) for key, row in final.items()},
            'paired_vs_base_k50_marginal': [compare(base.name, final[base.name], 0., key, row, dev_gpu_s, 1.)
                                            for key, row in final.items() if key != base.name],
            'paired_vs_base_k50_total': [compare(base.name, final[base.name], original_calibration, key, row,
                                                original_search + dev_gpu_s, 1.)
                                        for key, row in final.items() if key != base.name]})
    atomic_json(out / 'status.json', {'state': 'COMPLETE'})


if __name__ == '__main__':
    main()
