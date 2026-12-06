#!/usr/bin/env python3
"""Verify Countdown K50 completion and launch the same-3090 serving comparison."""

import argparse
import csv
import fcntl
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from formal_discovery import atomic_json, digest, read_json


BASE_ARMS = ('base_k10_batched', 'base_k50_batched')
METHOD = 'tandem10_uniform_exact'
WAVES = (6, 4)
INGRESS = 32
SPLIT_SIZES = {'support': 120, 'dev': 64, 'test': 256}
ENGINE = {'max_loras': 8, 'max_num_seqs': 128, 'max_num_batched_tokens': 8192, 'gpu_util': .80}


def gpu_idle_index(inventory, processes, uuid):
    devices = list(csv.reader(inventory.splitlines(), skipinitialspace=True))
    pci_order = sorted(devices, key=lambda row: row[2].casefold())
    matching = [(ordinal, row) for ordinal, row in enumerate(pci_order) if row[1] == uuid]
    if len(matching) != 1:
        raise ValueError(f'Expected exactly one physical device for {uuid}')
    pci_ordinal, (index, _, _, used, utilization) = matching[0]
    if int(index) != pci_ordinal:
        raise ValueError(f'NVML index and CUDA PCI order disagree for {uuid}')
    occupied = any(line.partition(',')[0].strip() == uuid for line in processes.splitlines())
    return pci_ordinal if int(used) < 500 and int(utilization) == 0 and not occupied else None


def current_gpu_idle_index(uuid):
    options = '--format=csv,noheader,nounits'
    inventory = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,pci.bus_id,memory.used,utilization.gpu',
                                         options], text=True)
    processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', options], text=True)
    return gpu_idle_index(inventory, processes, uuid)


def verify_visible_uuid(cuda, expected):
    if cuda.device_count() != 1:
        raise ValueError('Serving child must see exactly one CUDA device')
    observed = str(cuda.get_device_properties(0).uuid)
    if observed.lower().removeprefix('gpu-') != expected.lower().removeprefix('gpu-'):
        raise ValueError(f'CUDA selected a different GPU UUID: {observed}, expected {expected}')
    return observed


def audit_probe_summary(summary, size):
    arms = ('uniform', 'hidden', 'length_logprob', 'simple_confidence', 'prompt_verifier_first')
    panels = summary.get('test_arms', {})
    if summary.get('status') != 'COMPLETE' or set(panels) != {'20', '50'}:
        raise ValueError('Expected the complete K20/K50 Countdown readout')
    for horizon, panel in panels.items():
        if set(panel) != set(arms):
            raise ValueError(f'Unexpected K{horizon} probe arms')
        for name in arms:
            row = panel[name]
            wins, cover = row['wins'], row['coverage']
            if (len(wins) != size or len(cover) != size or any(type(x) is not bool for x in wins + cover)
                    or any(win and not cov for win, cov in zip(wins, cover))):
                raise ValueError(f'K{horizon} {name}: invalid question ledger')
            expected = {'accuracy_pct': 100 * sum(wins) / size, 'coverage_pct': 100 * sum(cover) / size,
                        'aggregation_loss_pp': 100 * (sum(cover) - sum(wins)) / size}
            for field, number in expected.items():
                if not math.isclose(row[field], number, abs_tol=1e-10):
                    raise ValueError(f'K{horizon} {name}: {field} does not match vectors')
            if name != 'prompt_verifier_first' and row.get('zero_flips') != 0:
                raise ValueError(f'K{horizon} {name}: expected zero replay flips')
    return panels['50']


def source_inputs(source, original_split):
    contract, split, settings, discovery, calibration = (read_json(source / name) for name in (
        'contract.json', 'split.json', 'serving/settings.json', 'discovery.json', 'serving/calibration.json'))
    for key, path in (('split_sha256', source / 'split.json'), ('contract_sha256', source / 'contract.json'),
                      ('discovery_sha256', source / 'discovery.json')):
        if digest(path) != settings[key]:
            raise ValueError(f'Formal source does not match its serving receipt: {key}')
    if (digest(original_split) != contract['split_sha256']
            or digest(Path(contract['model']) / 'config.json') != contract['model_config_sha256']
            or digest(Path(contract['official_checkout']) / 'data_handlers/countdown.py') != contract['handler_sha256']):
        raise ValueError('The model, source split or judge differs from discovery')
    original = read_json(original_split)
    if any(len(split[panel]) != count or split[panel] != original[panel] for panel, count in SPLIT_SIZES.items()):
        raise ValueError('Frozen Countdown questions or their order differ')
    return contract, split, discovery, {int(k): value for k, value in calibration.items()}


def collect_probe(probe, out, probe_split):
    expected = SPLIT_SIZES['test'] * 50
    if read_json(probe / 'contract.json')['split_sha256'] != digest(probe_split):
        raise ValueError('K50 probe did not use the requested Countdown split')
    path = probe / 'spectral_summary.json'
    summary = read_json(path)
    rows = audit_probe_summary(summary, SPLIT_SIZES['test'])
    covered, correct = [False] * SPLIT_SIZES['test'], [[] for _ in range(SPLIT_SIZES['test'])]
    tokens, count, time_s = 0, 0, 0.
    from formal_serving import weighted_winner

    for ballot_path in sorted((probe / 'ballots/probe_test').glob('*.json')):
        block = read_json(ballot_path)
        time_s += block['gpu_s']
        for row in block['rows']:
            slot, q = divmod(count, SPLIT_SIZES['test'])
            if (row['member'], row['q']) != (slot, q):
                raise ValueError(f'Missing or reordered probe ballot near {ballot_path.name}')
            covered[q] |= row['correct']
            correct[q].append((row['answer'], row['correct']))
            tokens += row['tokens']
            count += 1
    if count != expected or covered != rows['prompt_verifier_first']['wins']:
        raise ValueError('Raw K50 verification does not reproduce verifier-first coverage')
    order, weights = tuple(range(50)), (1,) * 50
    uniform_wins, uniform_answers = [], []
    for votes in correct:
        winner = weighted_winner(dict(enumerate(answer for answer, _ in votes)), weights, order)
        uniform_answers.append(winner)
        uniform_wins.append(any(answer == winner and bool(winner) and label for answer, label in votes))
    uniform = rows['uniform']
    if uniform_wins != uniform['wins'] or uniform_answers != uniform['winner'] or covered != uniform['coverage']:
        raise ValueError('Raw K50 verification does not reproduce uniform winners')
    atomic_json(out / 'countdown_k50_full_readout.json', summary)
    atomic_json(out / 'countdown_k50_audit.json', {
        'source_sha256': digest(path), 'complete_ballots': count, 'generated_tokens': tokens,
        'capture_gpu_s': time_s, 'uniform_winners_recomputed': True, 'verifier_coverage_recomputed': True,
        'all_arm_statistics_recomputed_from_frozen_question_flags': True,
    })


def measure_phase(args, mode):
    from dataclasses import replace
    import torch

    from formal_lora_runtime import LoRARuntime
    from formal_lora_serving import MemoryMonitor, evaluate_mixed
    from formal_serving import build_arms, evaluate

    observed_uuid = verify_visible_uuid(torch.cuda, args.gpu_uuid)
    contract, split, discovery, calibration = source_inputs(args.source, args.probe_split)
    specs = build_arms(discovery, calibration, 4)
    names = BASE_ARMS if mode == 'base' else (METHOD,)
    unfinished = [name for name in names if not (args.out / f'{name}.json').is_file()]
    if not unfinished:
        return
    update_status(args, 'STARTING_ENGINE', phase=mode)
    runtime = LoRARuntime(contract | ENGINE | {'adapter_dir': str(args.out / 'adapters')}, split,
                          enable_lora=mode == 'lora')
    setup_s = runtime.setup_s
    if runtime.vllm_version != '0.8.5.post1':
        raise ValueError(f'Unpinned runtime vLLM {runtime.vllm_version}')
    if mode == 'lora':
        # Warm the configured Multi-LoRA path on support. Count this outside warm service time.
        started = time.perf_counter()
        warm_voters = specs[METHOD].voters[:max(WAVES)]
        runtime.generate_mixed('support', [(slot, slot, voter) for slot, voter in enumerate(warm_voters)],
                               temperature=0., stream=50, max_tokens=16)
        setup_s += time.perf_counter() - started
    setup = {'wall_s': setup_s, 'vllm_version': runtime.vllm_version, 'lora_enabled': runtime.enable_lora,
             'cuda_visible_devices': os.environ['CUDA_VISIBLE_DEVICES'], 'torch_device_uuid': observed_uuid,
             'official_lora_request_module': runtime.request.__module__, 'model_setup_peak': runtime.memory_snapshot()}
    atomic_json(args.out / f'{mode}_engine_setup.json', setup)
    for name in unfinished:
        update_status(args, 'RUNNING', phase=mode, arm=name)
        arm = specs[name]
        with MemoryMonitor(args.gpu_uuid, .5) as memory:
            if mode == 'base':
                row = evaluate(runtime, 'test', arm, INGRESS, stream=2)
            else:
                row = evaluate_mixed(runtime, 'test', replace(arm, block=max(WAVES)), INGRESS, stream=32,
                                     wave_sizes=WAVES)
                if not row['vote_identity']['checked'] or row['vote_identity']['flips'] != 0:
                    raise RuntimeError('Multi-LoRA final vote identity audit failed')
        row['peak_memory'] = memory.report(row['start_unix_s'], row['end_unix_s'])
        row['allocated_one_gpu_s'] = row['end_unix_s'] - row['start_unix_s']
        row['allocated_gpu_hours'] = row['allocated_one_gpu_s'] / 3600
        row['runtime_setup'] = setup
        row['measurement'] = 'One RTX 3090, online wall from first ingress to last returned result; setup and shadow audit separated.'
        atomic_json(args.out / f'{name}.json', row)
        summarize(args)
    atomic_json(args.out / f'{mode}_base_probe.json', runtime.verify_base())


def summarize(args):
    from formal_serving import compare

    _, _, discovery, calibration = source_inputs(args.source, args.probe_split)
    names = (*BASE_ARMS, METHOD)
    rows = {name: read_json(args.out / f'{name}.json') for name in names if (args.out / f'{name}.json').is_file()}
    fields = ('accuracy_pct', 'allocated_one_gpu_s', 'allocated_gpu_hours', 'generated_tokens', 'prompt_tokens',
              'mean_calls', 'latency_p50_s', 'latency_p95_s', 'peak_memory', 'runtime_setup')
    points = {name: {key: row[key] for key in fields} | {
        'zero_flips': row['vote_identity']['flips'], 'audit_gpu_s': row['vote_identity']['audit_seconds'],
        'audit_generated_tokens': row['vote_identity']['audit_generated_tokens'],
        'fixed_offline_gpu_hours_including_runtime_setup': (
            row['runtime_setup']['wall_s'] + (discovery['primary']['allocated_gpu_s'] if name == METHOD else
                                              calibration[row['k']]['allocated_gpu_s'])) / 3600,
    } for name, row in rows.items()}
    paired = {}
    if METHOD in rows:
        for name in BASE_ARMS:
            if name not in rows:
                continue
            base_fixed = 3600 * points[name]['fixed_offline_gpu_hours_including_runtime_setup']
            candidate_fixed = 3600 * points[METHOD]['fixed_offline_gpu_hours_including_runtime_setup']
            paired[name] = compare(name, rows[name], base_fixed, METHOD, rows[METHOD], candidate_fixed, 1.)
            paired[name]['break_even_note'] = ('Linear extrapolation at fixed ingress with reported offline calibration or discovery'
                                                ' and one engine setup. Shadow audit excluded.')
    atomic_json(args.out / 'summary.json', {'gpu_uuid': args.gpu_uuid, 'status': 'COMPLETE' if len(rows) == 3 else 'PARTIAL',
                                           'arms': points, 'paired': paired})


def update_status(args, state, **details):
    atomic_json(args.out / 'status.json', {'state': state, 'gpu_uuid': args.gpu_uuid, 'time_unix': time.time(), **details})


def serve_when_idle(args, mode, lease):
    while True:
        index = current_gpu_idle_index(args.gpu_uuid)
        update_status(args, 'WAITING_FOR_GPU', next_phase=mode, first_empty_pci_index=index)
        if index is not None:
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                time.sleep(args.poll)
                continue
            try:
                time.sleep(3)
                if current_gpu_idle_index(args.gpu_uuid) == index:
                    command = [sys.executable, '-u', __file__, *sys.argv[1:], '--measure', mode]
                    env = os.environ | {'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES': str(index)}
                    update_status(args, 'DISPATCHING', next_phase=mode, pci_index=index)
                    subprocess.run(command, check=True, env=env, pass_fds=(lease.fileno(),))
                    return
            finally:
                fcntl.flock(lease, fcntl.LOCK_UN)
        time.sleep(args.poll)


def wait_and_launch(args):
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'handoff.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        source_inputs(args.source, args.probe_split)
        identity = {'gpu_uuid': args.gpu_uuid, 'ingress': INGRESS, 'engine_settings': ENGINE, 'waves': list(WAVES),
                    'device_policy': 'PCI_BUS_ID_numeric_index_verified_against_torch_UUID',
                    'run_sha256': digest(__file__), 'runtime_sha256': digest(Path(__file__).with_name('formal_lora_runtime.py')),
                    'source_sha256': {name: digest(args.source / name) for name in ('contract.json', 'split.json',
                                          'discovery.json', 'serving/calibration.json')},
                    'source_split_sha256': digest(args.probe_split), 'arms': [*BASE_ARMS, METHOD]}
        path = args.out / 'contract.json'
        if path.is_file() and read_json(path) != identity:
            raise ValueError('Resumed jobs must retain the hardware, source, serving code and arm settings')
        atomic_json(path, identity)
        while read_json(args.probe / 'progress.json')['status'] != 'COMPLETE':
            if read_json(args.probe / 'dispatch_status.json').get('state') == 'FAILED':
                raise RuntimeError('The upstream Countdown probe failed before emitting the final K50 receipt')
            update_status(args, 'WAITING_FOR_COUNTDOWN_K50', upstream=read_json(args.probe / 'progress.json'))
            time.sleep(args.poll)
        if not (args.out / 'countdown_k50_audit.json').is_file():
            update_status(args, 'AUDITING_COUNTDOWN_K50')
            collect_probe(args.probe, args.out, args.probe_split)
        lease_dir = Path.home() / 'thrift_method_sprint/gpu_dispatch_locks'
        lease_dir.mkdir(parents=True, exist_ok=True)
        with (lease_dir / f'{args.gpu_uuid}.lock').open('a') as lease:
            for mode in ('base', 'lora'):
                if not (args.out / f'{mode}_base_probe.json').is_file():
                    serve_when_idle(args, mode, lease)
        summarize(args)
        update_status(args, 'COMPLETE')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'probe', 'probe-split', 'out'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    parser.add_argument('--gpu-uuid', required=True)
    parser.add_argument('--poll', default=20., type=float)
    parser.add_argument('--measure', choices=('base', 'lora'), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.poll <= 0 or not args.gpu_uuid.startswith('GPU-'):
        parser.error('Need a positive poll interval and a physical GPU UUID')
    try:
        if args.measure:
            if os.environ.get('CUDA_DEVICE_ORDER') != 'PCI_BUS_ID' or not os.environ.get('CUDA_VISIBLE_DEVICES', '').isdigit():
                raise ValueError('Serving child requires PCI_BUS_ID order and one numeric CUDA device index')
            measure_phase(args, args.measure)
        else:
            wait_and_launch(args)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        if not isinstance(error, BlockingIOError):
            update_status(args, 'FAILED', error=str(error))
        raise


if __name__ == '__main__':
    main()
