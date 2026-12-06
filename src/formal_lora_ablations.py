#!/usr/bin/env python3
"""Paired rank-8 Reserve-SH controls on the locked BKS Qwen Countdown split."""

import argparse
from collections import Counter
import fcntl
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np

from formal_discovery import atomic_json, check_split, digest, read_json
from formal_serving import weighted_winner
from weighted_vote_replay import support_weights, tandem_order


FAMILIES = ('gaussian', 'speclr')
POLICIES = ('independent', 'antithetic')
PANELS = (tuple(range(16)), tuple(range(16, 48)), tuple(range(48, 120)))
K = 10


def write_or_verify(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f'Existing configuration differs at {path}')
        return
    atomic_json(path, value)


class Ledger:
    def __init__(self, runtime, out):
        self.runtime = runtime
        self.out = out

    def evaluate(self, panel, direction, questions):
        questions = list(questions)
        key = [panel, direction, questions]
        file_id = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:24]
        target = self.out / 'ballots' / panel / f'{file_id}.json'
        if target.exists():
            saved = read_json(target)
            if saved['key'] != key or [x['q'] for x in saved['rows']] != questions:
                raise ValueError(f'Unexpected checkpoint identity at {target}')
            return saved
        seed, _, _, sign = direction
        slot = 2 * seed + int(sign < 0)
        started = time.perf_counter()
        generated = self.runtime.generate(panel, [(slot, q) for q in questions], perturbation=tuple(direction))
        elapsed = time.perf_counter() - started
        rows = sorted(generated, key=lambda r: r['q'])
        if [x['q'] for x in rows] != questions or any(x['member'] != slot for x in rows):
            raise ValueError(f'Partial or unexpected ballots for {key}')
        result = {'key': key, 'rows': rows, 'allocated_gpu_s': elapsed,
                  'candidate_question_pairs': len(rows), 'generated_tokens': sum(x['tokens'] for x in rows),
                  'prompt_tokens': sum(x['prompt_tokens'] for x in rows)}
        if hasattr(self.runtime, 'memory_snapshot'):
            result['memory_observed_after_batch'] = self.runtime.memory_snapshot()
        atomic_json(target, result)
        return result


def cost(receipts):
    keys = ('candidate_question_pairs', 'generated_tokens', 'prompt_tokens', 'allocated_gpu_s')
    fields = dict.fromkeys(keys, 0)
    for row in receipts:
        for key in keys:
            fields[key] += row[key]
    return fields


def rank_by_support(members, scored):
    return sorted(members, key=lambda i: (-sum(round(100 * r['reward']) for r in scored[i]), i))


def search(ledger, initial, fresh, family, rescue, keep):
    directions = [[s, rms, family, 1] for s, rms in initial]
    receipts = [ledger.evaluate('support', d, PANELS[0]) for d in directions]
    scored = {i: row['rows'].copy() for i, row in enumerate(receipts)}
    if rescue:
        # Route each of the remaining slots to an S1 tail direction before S2.
        tail = rank_by_support(range(len(directions)), scored)[-len(fresh):]
        added = [directions[i][:3] + [-1] for i in tail]
    else:
        added = [[s, rms, family, 1] for s, rms in fresh]
    offset = len(directions)
    directions.extend(added)
    for i, d in enumerate(added, offset):
        row = ledger.evaluate('support', d, PANELS[0])
        receipts.append(row)
        scored[i] = row['rows'].copy()
    survivors = rank_by_support(range(len(directions)), scored)[:keep[0]]
    for stage, questions in enumerate(PANELS[1:]):
        for i in survivors:
            row = ledger.evaluate('support', directions[i], questions)
            receipts.append(row)
            scored[i].extend(row['rows'])
        survivors = rank_by_support(survivors, scored)
        if stage == 0:
            survivors = survivors[:keep[1]]
    s3 = [directions[i] for i in survivors]
    matrix = np.array([[r['correct'] for r in scored[i]] for i in survivors], dtype=bool)
    selected = sorted(tandem_order(matrix, K).tolist())
    record = {'s3': s3, 'support_correct': matrix.tolist(), 'top10': list(range(K)), 'tandem': selected,
              'discovery': cost(receipts)}
    return record


def error_correlation(matrix):
    error = 1 - matrix.astype(float)
    centered = error - error.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1)
    standardized = centered[norms > 0] / norms[norms > 0, None]
    pairs = np.triu_indices(len(standardized), 1)
    correlations = np.einsum('iq,jq->ij', standardized, standardized, optimize=False)[pairs]
    return {'mean_pairwise_error_pearson': float(correlations.mean()) if len(correlations) else None,
            'nonconstant_pairs': len(correlations)}


def dev_pool(receipts, tandem, top10):
    rows = [row['rows'] for row in receipts]
    matrix = np.array([[r['correct'] for r in ballots] for ballots in rows], dtype=bool)
    wrong = np.array([[not r['correct'] and r['answer'] not in ('', None) for r in ballots]
                      for ballots in rows], dtype=bool)
    coverage = matrix.any(axis=0)
    return {'s3_candidates': len(rows), 'oracle_coverage': float(coverage.mean()),
            'oracle_correct_per_question': coverage.tolist(), 'mean_candidate_accuracy': float(matrix.mean()),
            'mean_candidate_accuracy_per_question': matrix.mean(axis=0).tolist(),
            'valid_wrong_rate': float(wrong.mean()), 'pool_cost': cost(receipts),
            'pool_error_dependence': error_correlation(matrix),
            'tandem_error_dependence': error_correlation(matrix[tandem]),
            'top10_error_dependence': error_correlation(matrix[top10])}


def complete_vote(receipts, support, kind):
    weights = support_weights(np.array(support).mean(axis=1), kind)
    weights = [int(w) for w in weights]
    by_member = [r['rows'] for r in receipts]
    questions = []
    for rows in zip(*by_member):
        ballot = {i: row['answer'] for i, row in enumerate(rows)}
        winner = weighted_winner(ballot, weights, tuple(range(len(weights))))
        first = next((row for row in rows if row['answer'] == winner), None)
        correct = bool(winner not in ('', None) and first and first['correct'])
        coverage = any(row['correct'] for row in rows)
        wrong = Counter(r['answer'] for r in rows if not r['correct'] and r['answer'] not in ('', None))
        questions.append({'q': rows[0]['q'], 'answer': winner, 'correct': correct, 'coverage': coverage,
                          'aggregation_loss': coverage and not correct,
                          'top_wrong_mass': max(wrong.values(), default=0) / len(rows)})
    return {'questions': questions, 'calls_per_question': len(weights), 'weights': weights,
            'accuracy': float(np.mean([x['correct'] for x in questions])), 'full_vote_probe_cost': cost(receipts)}


def paired_interval(reference, proposal):
    a, b = np.asarray(reference, dtype=float), np.asarray(proposal, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or not len(a):
        raise ValueError('Expected same-length paired vectors')
    delta = 100 * (b - a)
    randomizer = np.random.default_rng(34421)
    samples = randomizer.integers(0, len(delta), size=(10_000, len(delta)))
    lo, hi = np.quantile(delta[samples].mean(axis=1), [.0125, .9875])
    return {'delta_pp': float(delta.mean()), 'ci97_5_pp': [float(lo), float(hi)], 'paired_questions': len(delta)}


def paired_exact_greater(reference, proposal):
    before, after = np.asarray(reference, dtype=bool), np.asarray(proposal, dtype=bool)
    gains = int((after & ~before).sum())
    harms = int((before & ~after).sum())
    n = gains + harms
    return {'gains': gains, 'harms': harms,
            'one_sided_exact_p': sum(math.comb(n, x) for x in range(gains, n + 1)) / 2**n}


def contrasts(arms):
    rows = {}
    for name, reference, proposal, primary in (
        ('speclr_vs_gaussian', 'gaussian_independent', 'speclr_independent', True),
        ('rescue_vs_independent', 'gaussian_independent', 'gaussian_antithetic', True),
        ('rescue_with_speclr', 'speclr_independent', 'speclr_antithetic', False),
    ):
        a, b = arms[reference], arms[proposal]
        a_votes = [r['correct'] for r in a['test']['tandem']['questions']]
        b_votes = [r['correct'] for r in b['test']['tandem']['questions']]
        terminal = paired_interval(a_votes, b_votes) | paired_exact_greater(a_votes, b_votes)
        oracle = paired_interval(a['dev_pool']['oracle_correct_per_question'], b['dev_pool']['oracle_correct_per_question'])
        pool_mean = paired_interval(a['dev_pool']['mean_candidate_accuracy_per_question'],
                                    b['dev_pool']['mean_candidate_accuracy_per_question'])
        advance = (primary and terminal['ci97_5_pp'][0] > 0 and terminal['one_sided_exact_p'] <= .025
                   and pool_mean['ci97_5_pp'][0] > 0)
        rows[name] = {'reference': reference, 'proposal': proposal, 'primary': primary,
                      'test_tandem_accuracy': terminal, 'dev_s3_oracle_coverage': oracle,
                      'dev_s3_mean_candidate_accuracy': pool_mean,
                      'current_method_decision': 'keep_as_ablation',
                      'next_stage': 'replicate_with_independent_search_seed' if advance else 'no_positive_primary_gate_at_this_seed'}
    return rows


def run_trial(runtime, out, seed, population, dev_size, test_size, audit_runtime=None):
    if not 64 <= population <= 128:
        raise ValueError('Population must be in [64, 128]')
    out.mkdir(parents=True, exist_ok=True)
    config = {'seed': seed, 'population': population, 'dev_size': dev_size, 'test_size': test_size,
              'panels': [len(x) for x in PANELS], 'rank': 8, 'keep': [2 * population // 3, 4 * K]}
    write_or_verify(out / 'trial.json', config)
    result = out / 'summary.json'
    if result.exists():
        return read_json(result)

    rng = random.Random(seed)
    seeds = rng.sample(range(2**31), population)
    all_directions = [(s, rng.choice((.0005, .001, .002))) for s in seeds]
    replacement = population // 3
    initial, fresh = all_directions[:-replacement], all_directions[-replacement:]
    ledger = Ledger(runtime, out)
    arms = {}
    for family in FAMILIES:
        for policy in POLICIES:
            name = f'{family}_{policy}'
            atomic_json(out / 'progress.json', {'stage': 'support', 'arm': name})
            arms[name] = search(ledger, initial, fresh, family, policy == 'antithetic', config['keep'])
    budget = population * 16 + config['keep'][0] * 32 + config['keep'][1] * 72
    if {arm['discovery']['candidate_question_pairs'] for arm in arms.values()} != {budget}:
        raise AssertionError('Arm discovery budgets differ')
    write_or_verify(out / 'frozen_rosters.json', arms)
    for name, arm in arms.items():
        atomic_json(out / 'progress.json', {'stage': 'dev', 'arm': name})
        dev = [ledger.evaluate('dev', d, range(dev_size)) for d in arm['s3']]
        arm['dev_pool'] = dev_pool(dev, arm['tandem'], arm['top10'])
    for name, arm in arms.items():
        atomic_json(out / 'progress.json', {'stage': 'test', 'arm': name})
        arms_test = {}
        for key, weighting in (('top10', 'uniform'), ('tandem', 'softmax')):
            ids = arm[key]
            voted = [ledger.evaluate('test', arm['s3'][i], range(test_size)) for i in ids]
            arms_test[key] = complete_vote(voted, [arm['support_correct'][i] for i in ids], weighting)
        arm['test'] = arms_test
    output = {'status': 'COMPLETE', 'configuration': config, 'arms': arms, 'contrasts': contrasts(arms),
              'physical_unique_checkpoint_cost': cost(read_json(p) for p in (out / 'ballots').glob('*/*.json')),
              'inference_scope': 'Question-paired conditional on one search seed. Two primary contrasts, Bonferroni 97.5% percentile intervals; independent search seeds needed to change main method.',
              'cost_scope': 'Equal logical discovery pairs and decode cap; realized tokens and occupied GPU seconds are measured. Shared candidate receipts count once physically and in each arm logically. Full K=10 test probes do not estimate serving speed.'}
    if audit_runtime is not None:
        output['runtime_audit'] = audit_runtime()
    atomic_json(result, output)
    atomic_json(out / 'progress.json', {'stage': 'COMPLETE'})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest='command', required=True).add_parser('run')
    command.add_argument('--source-run', type=Path, required=True)
    command.add_argument('--out', type=Path, required=True)
    command.add_argument('--search-seed', type=int, default=4401)
    command.add_argument('--population', type=int, default=96)
    args = parser.parse_args()

    from formal_lora_runtime import LoRARuntime

    source = args.source_run.resolve()
    out = args.out.resolve()
    split = read_json(source / 'split.json')
    check_split(split, 120)
    if tuple(len(split[key]) for key in ('support', 'dev', 'test')) != (120, 64, 256):
        raise ValueError('Expected the frozen 120/64/256 Countdown split')
    contract = read_json(source / 'contract.json') | {'adapter_dir': str(out / 'adapters'), 'rank': 8,
                                                      'seed': args.search_seed, 'family': 'gaussian'}
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'trial.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_or_verify(out / 'backend.json', {'runtime': contract, 'split_sha256': digest(source / 'split.json'),
            'runner_sha256': digest(__file__), 'runtime_sha256': digest(Path(__file__).with_name('formal_lora_runtime.py'))})
        if not (out / 'summary.json').exists():
            runtime = LoRARuntime(contract, split)
            run_trial(runtime, out, args.search_seed, args.population, len(split['dev']), len(split['test']),
                      audit_runtime=lambda: {'base_audit': runtime.verify_base(), 'memory': runtime.memory_snapshot()})
        elif read_json(out / 'trial.json')['population'] != args.population:
            raise ValueError('Existing trial configuration has a different population')
    print('FORMAL_LORA_ABLATIONS_DONE', flush=True)


if __name__ == '__main__':
    main()
