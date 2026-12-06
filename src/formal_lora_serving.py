#!/usr/bin/env python3
"""Measure BKS exact voting with serial and mixed frozen-base LoRA serving."""

import argparse
from collections import Counter
from dataclasses import replace
import os
from pathlib import Path
import subprocess
from threading import Event, Thread
import time

import numpy as np

import formal_serving as dense
from formal_discovery import atomic_json, digest, read_json


MIXED_ROSTERS = ('top10_uniform_exact', 'tandem10_uniform_exact', 'tandem10_softmax_exact')


def build_arms(discovery, calibration, base_chunk, mixed_width):
    arms = dense.build_arms(discovery, calibration, base_chunk)
    for key in MIXED_ROSTERS:
        name = key + '_mixed'
        arms[name] = replace(arms[key], name=name, block=mixed_width)
    return arms


def _route(runtime, split_name, arm, assignments, stream):
    if not assignments:
        return []
    requests = [(slot, q, arm.voters[slot]) for slot, q in assignments]
    rows = runtime.generate_mixed(split_name, requests, temperature=arm.temperature, stream=stream)
    if Counter((row['member'], row['q']) for row in rows) != Counter(assignments):
        raise ValueError(f'{arm.name}: mixed generation ballot IDs differ from the submitted requests')
    return rows


def first_certifiable_prefix(tally, remaining_weights):
    """Smallest extra prefix that could certify even if every new vote agrees."""
    top = tally.most_common(2)
    margin = (top[0][1] if top else 0) - (top[1][1] if len(top) == 2 else 0)
    remaining = sum(remaining_weights)
    mass = 0
    for width, weight in enumerate(remaining_weights, 1):
        mass += weight
        if 2 * mass > remaining - margin:
            return width
    return len(remaining_weights)


def evaluate_mixed(runtime, split_name, arm, ingress, stream, *, wave_sizes=None, adaptive_tail=False):
    """Certify only after each whole micro-wave, then independently complete omitted ballots."""
    size = len(runtime.split[split_name])
    k = len(arm.voters)
    if not size or ingress < 1 or arm.block < 2 or any(voter is None for voter in arm.voters):
        raise ValueError('Mixed serving requires adapters, a positive ingress and a multi-adapter wave')
    if (len(arm.weights) != k or not all(type(w) is int and w > 0 for w in arm.weights)
            or sorted(arm.priority) != list(range(k))):
        raise ValueError('Mixed certification requires positive integer weights and a fixed tie order')
    wave_sizes = tuple(wave_sizes) if wave_sizes is not None else tuple(min(arm.block, k - s) for s in range(0, k, arm.block))
    if not wave_sizes or sum(wave_sizes) != k or any(type(width) is not int or not 1 <= width <= arm.block for width in wave_sizes):
        raise ValueError('Wave sizes must partition the ordered committee within the configured maximum')
    if adaptive_tail and k - wave_sizes[0] > arm.block:
        raise ValueError('The adaptive tail must fit inside the engine adapter-capacity contract')
    widths = []
    start = 0
    for width in wave_sizes:
        widths.append(list(range(start, start + width)))
        start += width
    batches = [list(range(s, min(size, s + ingress))) for s in range(0, size, ingress)]
    ballots = [dict() for _ in range(size)]
    by_question = [[] for _ in range(size)]
    latencies, winners, online = {}, {}, []

    def record(rows):
        for row in rows:
            q = row['q']
            ballots[q][row['member']] = row['answer']
            by_question[q].append(row)

    start_unix = time.time()
    elapsed = 0.
    for indices in batches:
        started = time.perf_counter()
        active = dict.fromkeys(indices)
        totals = {q: Counter() for q in indices}
        remaining = {q: sum(arm.weights) for q in indices}
        wave = 0
        while active:
            if adaptive_tail and wave:
                assignments = []
                for q in active:
                    first = len(ballots[q])
                    needed = first_certifiable_prefix(totals[q], arm.weights[first:])
                    assignments.extend((s, q) for s in range(first, first + needed))
                assignments.sort()
            else:
                assignments = [(s, q) for s in widths[wave] for q in active]
            rows = _route(runtime, split_name, arm, assignments, stream)
            record(rows)
            online.extend(rows)
            for row in rows:
                q, weight = row['q'], arm.weights[row['member']]
                remaining[q] -= weight
                if row['answer'] not in ('', None):
                    totals[q][row['answer']] += weight
            decided = {}
            for q in active:
                winner = dense._certified_answer(totals[q], remaining[q])
                if winner is not None:
                    decided[q] = winner
                elif remaining[q] == 0:
                    decided[q] = dense.weighted_winner(ballots[q], arm.weights, arm.priority)
            finished = time.perf_counter() - started
            for q, winner in decided.items():
                winners[q] = winner
                latencies[q] = finished
                del active[q]
            wave += 1
        elapsed += time.perf_counter() - started
    end_unix = time.time()
    counts = [len(row) for row in ballots]

    audit_started = time.perf_counter()
    omitted = []
    for indices in batches:
        for slots in widths:
            rows = _route(runtime, split_name, arm, [(s, q) for s in slots for q in indices if s not in ballots[q]], stream)
            record(rows)
            omitted.extend(rows)
    audit_s = time.perf_counter() - audit_started
    if any(len(row) != k for row in ballots):
        raise ValueError(f'{arm.name}: audit did not complete every ballot')
    flips = sum(winners[q] != dense.weighted_winner(ballots[q], arm.weights, arm.priority) for q in range(size))
    questions = [dense._result_row(q, counts[q], by_question[q], winners[q], latencies[q]) for q in range(size)]
    return {'arm': arm.name, 'k': k, 'temperature': arm.temperature, 'weight_mass': list(arm.weights),
            'fixed_tie_priority': list(arm.priority), 'voter_ids': list(arm.voter_ids),
            'ingress_batch': ingress, 'ballot_block': arm.block, 'execution': 'mixed_adapter_micro_wave',
            'wave_sizes': list(wave_sizes), 'adaptive_tail': adaptive_tail, 'first_wave_stop_count': sum(n <= wave_sizes[0] for n in counts),
            'allocated_one_gpu_s': elapsed, 'wall_s': elapsed, 'start_unix_s': start_unix, 'end_unix_s': end_unix,
            'measurement': 'one dedicated GPU; online inference and adapter activation; separate audit',
            'generated_tokens': sum(row['tokens'] for row in online),
            'prompt_tokens': sum(row['prompt_tokens'] for row in online),
            'mean_calls': len(online) / size, 'accuracy_pct': 100 * sum(row['correct'] for row in questions) / size,
            'latency_p50_s': dense._latency_quantile(latencies.values(), .50),
            'latency_p95_s': dense._latency_quantile(latencies.values(), .95),
            'questions': questions, 'decoded_rows': online,
            'vote_identity': {'checked': True, 'flips': flips, 'skipped_calls_filled': len(omitted),
                              'audit_seconds': audit_s, 'audit_generated_tokens': sum(r['tokens'] for r in omitted),
                              'audit_rows': omitted}}


def _full_ballots(arm):
    rows = arm['decoded_rows'] + arm['vote_identity']['audit_rows']
    table = {(row['q'], row['member']): row for row in rows}
    expected = {(q['q'], slot) for q in arm['questions'] for slot in range(arm['k'])}
    if len(table) != len(rows) or expected != table.keys():
        raise ValueError(f'Incomplete or repeated full ballot ledger for {arm["arm"]}')
    return table


def compare_schedules(serial, mixed):
    fields = ('voter_ids', 'k', 'fixed_tie_priority', 'weight_mass', 'temperature', 'ingress_batch')
    if any(serial[k] != mixed[k] for k in fields):
        raise ValueError('Serial and mixed need the same frozen roster, order, weights and ingress')
    a, b = _full_ballots(serial), _full_ballots(mixed)
    seq_q, mix_q = serial['questions'], mixed['questions']
    if [q['q'] for q in seq_q] != [q['q'] for q in mix_q]:
        raise ValueError('Serial and mixed need aligned test questions')
    return {'full_ballot_count': len(a),
            'full_ballot_answer_disagreements': sum(a[key]['answer'] != b[key]['answer'] for key in a),
            'full_ballot_correctness_disagreements': sum(a[key]['correct'] != b[key]['correct'] for key in a),
            'online_answer_disagreements': sum(a['answer'] != b['answer'] for a, b in zip(seq_q, mix_q)),
            'mixed_minus_serial_calls_per_query': mixed['mean_calls'] - serial['mean_calls'],
            'mixed_minus_serial_gpu_s': mixed['allocated_one_gpu_s'] - serial['allocated_one_gpu_s'],
            'serial_over_mixed_gpu_time': serial['allocated_one_gpu_s'] / mixed['allocated_one_gpu_s'],
            'mixed_minus_serial_generated_tokens': mixed['generated_tokens'] - serial['generated_tokens'],
            'mixed_minus_serial_p50_s': mixed['latency_p50_s'] - serial['latency_p50_s'],
            'mixed_minus_serial_p95_s': mixed['latency_p95_s'] - serial['latency_p95_s'],
            'scope': 'same model/device/roster/priority and request seeds; scheduler and grouping differ; separate exact audits'}


def _error_correlation(table):
    items = [[not table[q, s]['correct'] for q in sorted({item for item, _ in table})]
             for s in sorted({slot for _, slot in table})]
    nonconstant = np.array([row for row in items if any(row) and not all(row)])
    if len(nonconstant) < 2:
        return {'mean_pearson_error_correlation': None, 'pair_count': 0}
    upper = np.triu_indices(len(nonconstant), k=1)
    values = np.corrcoef(nonconstant)[upper]
    return {'mean_pearson_error_correlation': float(values.mean()), 'pair_count': len(values)}


class MemoryMonitor:
    def __init__(self, gpu, interval):
        self.gpu, self.interval = gpu, interval
        self.samples, self.errors = [], []
        self.stop = Event()
        self.ready = Event()
        self.thread = Thread(target=self.poll, daemon=True)

    def poll(self):
        while not self.stop.is_set():
            try:
                proc = subprocess.run(['nvidia-smi', '-i', self.gpu, '--query-gpu=memory.used',
                                       '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=3, check=True)
                self.samples.append((time.time(), int(proc.stdout.strip())))
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                self.errors.append(str(exc))
            finally:
                self.ready.set()
            self.stop.wait(self.interval)

    def __enter__(self):
        self.thread.start()
        self.ready.wait(timeout=4)
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(timeout=4)

    def report(self, start, end):
        used = [value for stamp, value in self.samples if start <= stamp <= end]
        return {'peak_online_device_memory_mib_sampled': max(used, default=None), 'online_sample_count': len(used),
                'interval_s': self.interval, 'gpu_index_or_uuid': self.gpu,
                'scope': 'nvidia-smi sampled device occupancy; audit and warmup excluded', 'errors': self.errors[:3]}


def summarize(run_dir, margin):
    discovery = read_json(run_dir / 'discovery.json')
    dest = run_dir / 'serving'
    calibrated = read_json(dest / 'calibration.json')
    config = read_json(dest / 'settings.json')
    arms = build_arms(discovery, {int(k): v for k, v in calibrated.items()}, config['base_exact_chunk'], config['mixed_width'])
    measured = {name: read_json(dest / f'{name}.json') for name in arms if (dest / f'{name}.json').exists()}
    for name, row in measured.items():
        if arms[name].block and row['vote_identity']['flips'] != 0:
            raise ValueError(f'Failed or missing certification audit for {name}')
    fixed = {name: (calibrated[str(row['k'])]['allocated_gpu_s'] if name.startswith('base_') else
                    discovery['random_pool' if name.startswith('random_pool') else 'primary']['allocated_gpu_s'])
             for name, row in measured.items()}
    fixed_tokens = {name: (calibrated[str(row['k'])]['generated_tokens'] if name.startswith('base_') else
                           discovery['random_pool' if name.startswith('random_pool') else 'primary']['generated_tokens'])
                    for name, row in measured.items()}
    metric_names = ('accuracy_pct', 'allocated_one_gpu_s', 'generated_tokens', 'prompt_tokens', 'mean_calls',
                    'latency_p50_s', 'latency_p95_s', 'execution', 'memory')
    arm_summary = {}
    for name, row in measured.items():
        questions = row['questions']
        arm_summary[name] = {key: row[key] for key in metric_names} | {
            'audit_flips': row['vote_identity']['flips'], 'audit_gpu_s': row['vote_identity']['audit_seconds'],
            'discovery_or_calibration_gpu_s': fixed[name], 'discovery_or_calibration_tokens': fixed_tokens[name],
            'full_answer_coverage_pct': 100. * np.mean([q['full_answer_coverage'] for q in questions]),
            'full_aggregation_loss_pct': 100. * np.mean([q['full_aggregation_loss'] for q in questions]),
            **_error_correlation(_full_ballots(row)),
        }
    comparisons = [dense.compare(b, br, fixed[b], m, mr, fixed[m], margin)
                   for b, br in measured.items() if b.startswith('base_')
                   for m, mr in measured.items() if not m.startswith('base_')]
    for a, b in (('top10_uniform_exact', 'tandem10_uniform_exact'),
                 ('tandem10_uniform_exact', 'tandem10_softmax_exact'),
                 ('random_pool_top10_exact', 'top10_uniform_exact')):
        if {a, b} <= measured.keys():
            comparisons.append(dense.compare(a, measured[a], fixed[a], b, measured[b], fixed[b], margin))
    contrasts = {}
    for serial in MIXED_ROSTERS:
        mixed = serial + '_mixed'
        if {serial, mixed} <= measured.keys():
            contrasts[serial] = compare_schedules(measured[serial], measured[mixed])
            contrasts[serial]['paired_quality'] = dense.compare(
                serial, measured[serial], fixed[serial], mixed, measured[mixed], fixed[mixed], margin)
    frontier = {}
    for requests in (100, 1000, 10000, 100000, 1000000):
        points = {name: {'accuracy_pct': row['accuracy_pct'],
                         'total_gpu_s': fixed[name] + requests * row['allocated_one_gpu_s'] / len(row['questions']),
                         'total_generated_tokens': fixed_tokens[name] + requests * row['generated_tokens'] / len(row['questions'])}
                  for name, row in measured.items()}
        nondominated = [name for name, point in points.items() if not any(
            other['total_gpu_s'] <= point['total_gpu_s'] and other['accuracy_pct'] >= point['accuracy_pct'] and
            (other['total_gpu_s'] < point['total_gpu_s'] or other['accuracy_pct'] > point['accuracy_pct']) for other in points.values())]
        frontier[requests] = {'points': points, 'nondominated': nondominated}
    output = {'completed_arms': list(measured), 'missing_arms': [name for name in arms if name not in measured],
              'per_arm': arm_summary, 'serial_vs_mixed': contrasts, 'paired_quality_and_break_even': comparisons,
              'point_estimate_frontiers': frontier,
              'scope': 'same 3090 comparisons; dense A6000 split alignment does not identify a hardware-normalized speedup',
              'cost_scope': 'strategy-specific measured work, warm engine; engine setup and audit logged separately; shared discovery charged once'}
    atomic_json(dest / 'summary.json', output)
    return output


def run(args):
    from formal_lora_runtime import LoRARuntime

    split_path = args.run_dir / 'split.json'
    contract_path = args.run_dir / 'contract.json'
    discovery_path = args.run_dir / 'discovery.json'
    split, contract = read_json(split_path), read_json(contract_path)
    if args.mixed_width > contract['max_loras']:
        raise ValueError('A requested micro-wave exceeds the engine adapter capacity')
    config = {'split_sha256': digest(split_path), 'discovery_sha256': digest(discovery_path),
              'contract_sha256': digest(contract_path), 'runner_sha256': digest(__file__),
              'dense_serving_sha256': digest(dense.__file__), 'ingress_batch': args.ingress_batch,
              'base_exact_chunk': args.base_exact_chunk, 'mixed_width': args.mixed_width, 'gpu_util': args.gpu_util,
              'temperatures': list(args.temperatures), 'gpu': args.memory_gpu,
              'memory_poll_s': args.memory_poll_s, 'margin_pp': args.margin_pp}
    dest = args.run_dir / 'serving'
    settings = dest / 'settings.json'
    if settings.exists() and read_json(settings) != config:
        raise ValueError('Different serving settings already exist for this run')
    atomic_json(settings, config)
    runtime_settings = contract | ({'gpu_util': args.gpu_util} if args.gpu_util is not None else {})
    runtime = LoRARuntime(runtime_settings, split)
    atomic_json(dest / f'engine_setup_{time.time_ns()}.json',
                {'allocated_gpu_s': runtime.setup_s, 'runtime_memory': runtime.memory_snapshot()})
    calibration = dense._calibrate(runtime, split, args.ingress_batch, args.temperatures, dest, read_json, atomic_json)
    arms = build_arms(read_json(discovery_path), calibration, args.base_exact_chunk, args.mixed_width)
    names = args.arms or list(arms)
    if set(names) - arms.keys():
        raise ValueError(f'Unknown serving arms: {sorted(set(names) - arms.keys())}')
    for name in names:
        path = dest / f'{name}.json'
        if path.exists():
            continue
        arm = arms[name]
        print(f'LoRA serving {name}', flush=True)
        with MemoryMonitor(args.memory_gpu, args.memory_poll_s) as observer:
            if name.endswith('_mixed'):
                result = evaluate_mixed(runtime, 'test', arm, args.ingress_batch, stream=2)
            else:
                result = dense.evaluate(runtime, 'test', arm, args.ingress_batch, stream=2, audit=bool(arm.block))
                result['execution'] = 'base' if name.startswith('base_') else 'serial_adapter'
        result['memory'] = observer.report(result['start_unix_s'], result['end_unix_s'])
        atomic_json(path, result)
        summary = summarize(args.run_dir, args.margin_pp)
        print(f'{name} complete ({len(summary["completed_arms"])}/{len(arms)})', flush=True)
    summary = summarize(args.run_dir, args.margin_pp)
    print('FORMAL_LORA_SERVING_DONE' if not summary['missing_arms'] else 'FORMAL_LORA_SERVING_PARTIAL', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    live = commands.add_parser('run')
    live.add_argument('--run-dir', required=True, type=Path)
    live.add_argument('--mixed-width', type=int, default=2)
    live.add_argument('--ingress-batch', type=int, default=16)
    live.add_argument('--base-exact-chunk', type=int, default=4)
    live.add_argument('--gpu-util', type=float)
    live.add_argument('--arms', nargs='+')
    live.add_argument('--temperatures', nargs='+', type=float, default=(.3, .6, 1.0))
    live.add_argument('--margin-pp', type=float, default=1.)
    live.add_argument('--memory-gpu', default=os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0])
    live.add_argument('--memory-poll-s', type=float, default=.5)
    summary = commands.add_parser('summarize')
    summary.add_argument('--run-dir', required=True, type=Path)
    summary.add_argument('--margin-pp', type=float, default=1.)
    args = parser.parse_args()
    if args.command == 'run':
        if min(args.base_exact_chunk, args.ingress_batch, args.memory_poll_s) <= 0 or args.mixed_width < 2:
            parser.error('Ingress, block and sampling times must be positive and mixed width at least two')
        run(args)
    else:
        summarize(args.run_dir, args.margin_pp)


if __name__ == '__main__':
    main()
