#!/usr/bin/env python3
"""Measure live Countdown serving, audit exact voting, and price the cost frontier."""

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import itertools
import math
from pathlib import Path
import time

import numpy as np

from weighted_vote_replay import ETA, TAU, TANDEM_LAMBDA, support_weights, tandem_order


@dataclass(frozen=True)
class Arm:
    name: str
    voters: tuple  # for each execution slot: (seed, sigma), or None for base decoding
    weights: tuple
    priority: tuple  # execution slots in fixed tie-break order
    temperature: float
    block: int  # 0 submits every ballot together; positive retains the online stop check
    voter_ids: tuple = ()


def weighted_winner(ballots, weights, priority):
    totals = Counter()
    for slot in priority:
        answer = ballots.get(slot, '')
        if answer not in ('', None):
            totals[answer] += weights[slot]
    return totals.most_common(1)[0][0] if totals else ''


def _certified_answer(totals, remaining):
    leaders = totals.most_common(2)
    if not leaders:
        return None
    top, first = leaders[0]
    second = leaders[1][1] if len(leaders) > 1 else 0
    return top if first > second + remaining else None


def _generate(runtime, split_name, arm, slots, indices, stream):
    if not slots or not indices:
        return []
    assignments = [(slot, q) for slot in slots for q in indices]
    if all(arm.voters[slot] is None for slot in slots):
        outputs = runtime.generate(split_name, assignments, temperature=arm.temperature, stream=stream)
    else:
        outputs = []
        for slot in slots:
            outputs.extend(runtime.generate(split_name, [(slot, q) for q in indices],
                                              temperature=arm.temperature, perturbation=arm.voters[slot], stream=stream))
    identities = [(row['member'], row['q']) for row in outputs]
    if Counter(identities) != Counter(assignments):
        raise ValueError(f'{arm.name}: generated ballot IDs do not match submitted requests')
    return outputs


def _latency_quantile(durations, fraction):
    return sorted(durations)[math.ceil(len(durations) * fraction) - 1]


def _result_row(q, calls, rows, winner, latency):
    correct = any(row['answer'] == winner and row['correct'] for row in rows) if winner not in ('', None) else False
    coverage = any(row['correct'] for row in rows)
    wrong = Counter(row['answer'] for row in rows if row['answer'] not in ('', None) and not row['correct'])
    return {'q': q, 'answer': winner, 'correct': correct, 'decision_s': latency, 'calls': calls,
            'full_answer_coverage': coverage, 'full_aggregation_loss': coverage and not correct,
            'full_wrong_valid_ballots': sum(wrong.values()), 'full_top_wrong_ballots': max(wrong.values(), default=0)}


def evaluate(runtime, split_name, arm, ingress, stream, audit=False, question_count=None):
    """Run independently timed fixed-ingress groups, then complete skipped ballots separately."""
    size = question_count if question_count is not None else len(runtime.split[split_name])
    k = len(arm.voters)
    if (not size or ingress < 1 or k < 1 or len(arm.weights) != k or min(arm.weights) < 1
            or sorted(arm.priority) != list(range(k)) or arm.block < 0):
        raise ValueError(f'Invalid voter or ingress configuration for {arm.name}')
    batches = [list(range(start, min(start + ingress, size))) for start in range(0, size, ingress)]
    remaining = sum(arm.weights)
    ballots = [dict() for _ in range(size)]
    by_question = [[] for _ in range(size)]
    latencies = {}
    online_winners = {}
    called = []
    elapsed = 0.0
    run_started = time.time()
    for indices in batches:
        started = time.perf_counter()
        active = dict.fromkeys(indices)
        totals = {q: Counter() for q in indices}
        pending = remaining
        width = arm.block or k
        for left in range(0, k, width):
            right = min(left + width, k)
            slots = list(range(left, right))
            outputs = _generate(runtime, split_name, arm, slots, list(active), stream)
            pending -= sum(arm.weights[left:right])
            for row in outputs:
                q, slot, answer = row['q'], row['member'], row['answer']
                ballots[q][slot] = answer
                by_question[q].append(row)
                if answer not in ('', None):
                    totals[q][answer] += arm.weights[slot]
            called.extend(outputs)
            done = {}
            for q in active:
                decided = _certified_answer(totals[q], pending) if arm.block else None
                if decided is not None or right == k:
                    done[q] = decided if decided is not None else weighted_winner(ballots[q], arm.weights, arm.priority)
            finished = time.perf_counter() - started
            for q, decision in done.items():
                latencies[q] = finished
                online_winners[q] = decision
                del active[q]
            if not active:
                break
        elapsed += time.perf_counter() - started
    run_stopped = time.time()
    online_counts = [len(row) for row in ballots]

    omitted = []
    audit_started = time.perf_counter()
    if audit:
        for indices in batches:
            if all(candidate is None for candidate in arm.voters):
                assignments = [(slot, q) for q in indices for slot in range(k) if slot not in ballots[q]]
                if assignments:
                    outputs = runtime.generate(split_name, assignments, temperature=arm.temperature, stream=stream)
                    if Counter((r['member'], r['q']) for r in outputs) != Counter(assignments):
                        raise ValueError('Base audit did not return each missing ballot')
                    omitted.extend(outputs)
            else:
                for slot in range(k):
                    omitted.extend(_generate(runtime, split_name, arm, [slot],
                                             [q for q in indices if slot not in ballots[q]], stream))
    for row in omitted:
        q, slot = row['q'], row['member']
        ballots[q][slot] = row['answer']
        by_question[q].append(row)
    audit_s = time.perf_counter() - audit_started if audit else 0.0
    if audit and any(len(row) != k for row in ballots):
        raise ValueError(f'{arm.name}: missing ballots after same-stream completion')
    flips = sum(online_winners[q] != weighted_winner(ballots[q], arm.weights, arm.priority) for q in range(size)) if audit else None
    questions = [_result_row(q, online_counts[q], by_question[q], online_winners[q], latencies[q]) for q in range(size)]
    return {'arm': arm.name, 'k': k, 'temperature': arm.temperature,
            'weight_mass': list(arm.weights), 'fixed_tie_priority': list(arm.priority),
            'voter_ids': list(arm.voter_ids), 'ingress_batch': ingress, 'ballot_block': arm.block,
            'allocated_one_gpu_s': elapsed, 'wall_s': elapsed, 'start_unix_s': run_started, 'end_unix_s': run_stopped,
            'measurement': 'one dedicated GPU; ingress group latency through return from the resolving generation call; audit excluded',
            'generated_tokens': sum(row['tokens'] for row in called),
            'prompt_tokens': sum(row['prompt_tokens'] for row in called),
            'mean_calls': len(called) / size, 'accuracy_pct': 100 * sum(row['correct'] for row in questions) / size,
            'latency_p50_s': _latency_quantile(latencies.values(), .50),
            'latency_p95_s': _latency_quantile(latencies.values(), .95),
            'questions': questions, 'decoded_rows': called,
            'vote_identity': {'checked': audit, 'flips': flips, 'skipped_calls_filled': len(omitted),
                              'audit_seconds': audit_s, 'audit_generated_tokens': sum(row['tokens'] for row in omitted),
                              'audit_rows': omitted}}


def _expert_arm(name, candidates, kind):
    accuracy = np.array([np.mean(row['correct']) for row in candidates], dtype=float)
    weights = support_weights(accuracy, kind)
    order = np.argsort(-weights, kind='stable').tolist()
    positions = {rank: slot for slot, rank in enumerate(order)}
    return Arm(name, tuple((candidates[r]['seed'], candidates[r]['sigma']) for r in order),
               tuple(int(weights[r]) for r in order), tuple(positions[r] for r in range(len(order))), 0.0, 1,
               tuple(candidates[r]['id'] for r in order))


def build_arms(discovery, calibration, base_chunk, shortlist=50):
    main = discovery['primary']['candidates'][:shortlist]
    random = discovery['random_pool']['candidates'][:10]
    if len(main) < 10 or len(random) < 10:
        raise ValueError('The two discovery branches need 10 fully observed support candidates each')
    correctness = np.array([row['correct'] for row in main], dtype=bool)
    if correctness.ndim != 2 or correctness.shape[1] < 1:
        raise ValueError('The primary shortlist must have aligned support correctness traces')
    tandem = [main[index] for index in sorted(tandem_order(correctness, 10).tolist())]
    experts = [_expert_arm('top10_uniform_exact', main[:10], 'uniform'),
               _expert_arm('tandem10_uniform_exact', tandem, 'uniform'),
               _expert_arm('tandem10_softmax_exact', tandem, 'softmax'),
               _expert_arm('random_pool_top10_exact', random, 'uniform')]
    baselines = [Arm(f'base_k{k}_{mode}', (None,) * k, (1,) * k, tuple(range(k)),
                     calibration[k]['selected_temperature'], chunk)
                 for k in (10, 50) for mode, chunk in (('batched', 0), ('exact', base_chunk))]
    return {arm.name: arm for arm in baselines + experts}


def _calibrate(runtime, split, ingress, temperatures, dest, read_json, atomic_json):
    settings = {}
    # All temperatures and caps are selected on dev; the two K values may prefer different temperatures.
    for k in (10, 50):
        records = []
        for temp in temperatures:
            path = dest / f'calibration_k{k}_t{temp:g}.json'
            if not path.exists():
                arm = Arm(path.stem, (None,) * k, (1,) * k, tuple(range(k)), temp, 0)
                atomic_json(path, evaluate(runtime, 'dev', arm, ingress, stream=1, question_count=len(split['dev'])))
            records.append(read_json(path))
        chosen = min(records, key=lambda r: (-r['accuracy_pct'], r['generated_tokens'], r['temperature']))
        settings[k] = {'selected_temperature': chosen['temperature'], 'selected_dev_accuracy_pct': chosen['accuracy_pct'],
                       'allocated_gpu_s': sum(r['allocated_one_gpu_s'] for r in records),
                       'generated_tokens': sum(r['generated_tokens'] for r in records),
                       'dev_scores': [{key: row[key] for key in ('temperature', 'accuracy_pct', 'generated_tokens', 'allocated_one_gpu_s')}
                                      for row in records]}
    atomic_json(dest / 'calibration.json', settings)
    return settings


def compare(base_name, base, base_offline, method_name, method, method_offline, margin):
    ba, me = base['questions'], method['questions']
    if [row['q'] for row in ba] != [row['q'] for row in me] or not ba:
        raise ValueError('Frontier inference requires paired predictions on the exact same locked questions')
    diff = np.array([int(y['correct']) - int(x['correct']) for x, y in zip(ba, me)], dtype=float)
    rng = np.random.default_rng(7231)
    boot = rng.integers(0, len(diff), size=(3000, len(diff)))
    lower, upper = (100 * np.quantile(diff[boot].mean(axis=1), [.025, .975])).tolist()
    base_per_q = base['allocated_one_gpu_s'] / len(diff)
    method_per_q = method['allocated_one_gpu_s'] / len(diff)
    revenue = base_per_q - method_per_q
    fixed_diff = method_offline - base_offline
    crossover = max(0, math.ceil(fixed_diff / revenue)) if revenue > 0 and lower >= -margin else None
    return {'baseline': base_name, 'method': method_name, 'paired_questions': len(diff),
            'accuracy_delta_pp': float(100 * diff.mean()), 'paired_question_bootstrap_ci95_pp': [lower, upper],
            'noninferiority_margin_pp': margin, 'noninferiority_supported': lower >= -margin,
            'base_offline_gpu_s': base_offline, 'method_offline_gpu_s': method_offline,
            'base_serving_gpu_s_per_request': base_per_q, 'method_serving_gpu_s_per_request': method_per_q,
            'break_even_requests': crossover,
            'break_even_note': 'linear warm-service extrapolation at this ingress batch size; fixed roster and deterministic accounting; setup and audit excluded'}


def summarize(run_dir, margin):
    from formal_discovery import atomic_json, read_json

    discovery = read_json(run_dir / 'discovery.json')
    dest = run_dir / 'serving'
    calibration = read_json(dest / 'calibration.json')
    expected = build_arms(discovery, {int(k): value for k, value in calibration.items()}, 1)
    measured = {name: read_json(dest / f'{name}.json') for name in expected if (dest / f'{name}.json').exists()}
    for row in measured.values():
        if row['ballot_block'] and row['vote_identity']['flips'] != 0:
            raise ValueError(f'{row["arm"]}: exact-vote certificate failed or audit missing')
    offline = {name: (calibration[name.split('_')[1][1:]]['allocated_gpu_s'] if name.startswith('base_') else
                      discovery['random_pool' if name.startswith('random_pool') else 'primary']['allocated_gpu_s']) for name in measured}
    offline_tokens = {name: (calibration[name.split('_')[1][1:]]['generated_tokens'] if name.startswith('base_') else
                             discovery['random_pool' if name.startswith('random_pool') else 'primary']['generated_tokens']) for name in measured}
    volumes = (100, 1000, 10000, 100000, 1000000)
    listing = {name: {key: r[key] for key in ('accuracy_pct', 'allocated_one_gpu_s', 'generated_tokens', 'prompt_tokens', 'mean_calls',
                                              'latency_p50_s', 'latency_p95_s')} for name, r in measured.items()}
    for name, row in measured.items():
        questions = row['questions']
        full_calls = len(questions) * row['k']
        listing[name].update({
            'full_answer_coverage_pct': 100 * sum(x['full_answer_coverage'] for x in questions) / len(questions),
            'full_aggregation_loss_pct': 100 * sum(x['full_aggregation_loss'] for x in questions) / len(questions),
            'full_valid_wrong_ballot_pct': 100 * sum(x['full_wrong_valid_ballots'] for x in questions) / full_calls,
            'full_top_wrong_ballot_mass_pct': 100 * sum(x['full_top_wrong_ballots'] for x in questions) / full_calls,
            'audit_flips': row['vote_identity']['flips'], 'audit_skip_fill_gpu_s': row['vote_identity']['audit_seconds'],
        })
    frontier = {}
    for n in volumes:
        points = {name: {'total_gpu_s': offline[name] + n * r['allocated_one_gpu_s'] / len(r['questions']),
                         'total_generated_tokens': offline_tokens[name] + n * r['generated_tokens'] / len(r['questions']),
                         'accuracy_pct': r['accuracy_pct']} for name, r in measured.items()}
        nondominated = [name for name, point in points.items() if not any(
            other['total_gpu_s'] <= point['total_gpu_s'] and other['accuracy_pct'] >= point['accuracy_pct'] and
            (other['total_gpu_s'] < point['total_gpu_s'] or other['accuracy_pct'] > point['accuracy_pct']) for other in points.values())]
        frontier[n] = {'points': points, 'nondominated': nondominated}
    comparisons = [compare(base, br, offline[base], expert, er, offline[expert], margin)
                   for base, br in measured.items() if base.startswith('base_')
                   for expert, er in measured.items() if not expert.startswith('base_')]
    contrasts = (('top10_uniform_exact', 'tandem10_uniform_exact'),
                 ('tandem10_uniform_exact', 'tandem10_softmax_exact'),
                 ('top10_uniform_exact', 'tandem10_softmax_exact'),
                 ('random_pool_top10_exact', 'top10_uniform_exact'))
    ablations = [compare(base, measured[base], offline[base], method, measured[method], offline[method], margin)
                 for base, method in contrasts if {base, method} <= measured.keys()]
    batch_checks = {k: sum(a['answer'] != b['answer'] for a, b in zip(
                    measured[f'base_k{k}_batched']['questions'], measured[f'base_k{k}_exact']['questions']))
                    for k in (10, 50) if {f'base_k{k}_batched', f'base_k{k}_exact'} <= measured.keys()}
    output = {'completed_arms': list(measured), 'missing_arms': [name for name in expected if name not in measured],
              'cost_scope': 'measured strategy-specific offline and online cost; a shared shortlist is charged once per simulated deployment; engine setup and verification audit separately logged',
              'per_arm': listing, 'primary_discovery_pairs': discovery['primary']['candidate_question_pairs'],
              'random_pool_discovery_pairs': discovery['random_pool']['candidate_question_pairs'],
              'same_seed_base_batched_vs_exact_answer_differences': batch_checks,
              'paired_quality_and_break_even': comparisons, 'expert_ablations': ablations,
              'point_estimate_frontiers': frontier}
    atomic_json(dest / 'summary.json', output)
    return output


def run(args):
    from formal_discovery import Runtime, atomic_json, read_json

    split_hash = hashlib.sha256((args.run_dir / 'split.json').read_bytes()).hexdigest()
    contract = read_json(args.run_dir / 'contract.json')
    split = read_json(args.run_dir / 'split.json')
    dest = args.run_dir / 'serving'
    dest.mkdir(exist_ok=True)
    runtime_config = {**contract, 'gpu_util': args.gpu_util, 'max_num_seqs': args.max_num_seqs,
                      'max_num_batched_tokens': args.max_num_batched_tokens}
    config = {'split_sha256': split_hash, 'gpu_util': args.gpu_util, 'max_num_seqs': args.max_num_seqs,
              'max_num_batched_tokens': args.max_num_batched_tokens, 'ingress_batch': args.ingress_batch,
              'base_exact_chunk': args.base_exact_chunk, 'softmax': {'eta': ETA, 'tau': TAU},
              'tandem_lambda': TANDEM_LAMBDA, 'temperatures': list(args.temperatures)}
    saved_config = dest / 'settings.json'
    if saved_config.exists() and read_json(saved_config) != config:
        raise ValueError('Serving configuration differs from existing measurements; use a distinct run directory')
    atomic_json(saved_config, config)
    print('Starting serving engine', flush=True)
    setup_started = time.perf_counter()
    runtime = Runtime(runtime_config, split)
    atomic_json(dest / f'setup_{time.time_ns()}.json', {'allocated_gpu_s': time.perf_counter() - setup_started})
    calibration = _calibrate(runtime, split, args.ingress_batch, args.temperatures, dest, read_json, atomic_json)
    if args.calibration_only:
        return
    discovery = read_json(args.run_dir / 'discovery.json')
    arms = build_arms(discovery, calibration, args.base_exact_chunk)
    names = args.arms or list(arms)
    for name in names:
        if name not in arms:
            raise ValueError(f'Unknown serving arm {name!r}')
        path = dest / f'{name}.json'
        if path.exists():
            continue
        print(f'Serving {name}', flush=True)
        result = evaluate(runtime, 'test', arms[name], args.ingress_batch, stream=2, audit=bool(arms[name].block),
                          question_count=len(split['test']))
        atomic_json(path, result)
        if arms[name].block and result['vote_identity']['flips'] != 0:
            raise ValueError(f'{name}: observed an invalid exact-vote certificate; full audit persisted')
        print(f'{name}: {result["accuracy_pct"]:.3f}% at {result["mean_calls"]:.3f} calls per question', flush=True)
        summarize(args.run_dir, args.margin_pp)
    summarize(args.run_dir, args.margin_pp)
    print('FORMAL_SERVING_DONE', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    serve = commands.add_parser('run')
    serve.add_argument('--run-dir', type=Path, required=True)
    serve.add_argument('--arms', nargs='+')
    serve.add_argument('--calibration-only', action='store_true')
    serve.add_argument('--gpu-util', type=float, default=.58)
    serve.add_argument('--max-num-seqs', type=int, default=64)
    serve.add_argument('--max-num-batched-tokens', type=int, default=8192)
    serve.add_argument('--ingress-batch', type=int, default=16)
    serve.add_argument('--base-exact-chunk', type=int, default=4)
    serve.add_argument('--temperatures', nargs='+', type=float, default=(.3, .6, 1.0))
    serve.add_argument('--margin-pp', type=float, default=1.)
    summary = commands.add_parser('summarize')
    summary.add_argument('--run-dir', type=Path, required=True)
    summary.add_argument('--margin-pp', type=float, default=1.)
    args = parser.parse_args()
    if args.command == 'run':
        if args.base_exact_chunk < 1 or args.ingress_batch < 1 or len(set(args.temperatures)) != len(args.temperatures):
            parser.error('Ingress and exact-stop block sizes must be positive and temperatures unique')
        run(args)
    else:
        summarize(args.run_dir, args.margin_pp)


if __name__ == '__main__':
    main()
