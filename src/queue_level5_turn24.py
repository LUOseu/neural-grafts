#!/usr/bin/env python3
"""Persistent dev-only A6000 jobs. Each enumerated job leases an idle GPU UUID."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from formal_discovery import atomic_json, read_json
from level5_dev_handoff import idle_uuid

POLL_S = 15
SETTLE_S = 5
BASE = Path.home() / 'thrift_method_sprint'
RELEASE = Path(__file__).resolve().parent
OUT = BASE / 'results' / 'level5_turn24'
OLD = BASE / 'results'
MODEL = '/home/share/Qwen2.5-7B-Instruct'
PEFT_PY = BASE / 'official_baseline_checkouts/envs/peft-0.15.2/bin/python'


def state(path, status, **details):
    atomic_json(path, {'status': status, 'time_utc': datetime.now(timezone.utc).isoformat(), **details})


def available(preference):
    def query(argument):
        return subprocess.check_output(['nvidia-smi', argument, '--format=csv,noheader,nounits'],
                                       text=True, timeout=12)
    try:
        return idle_uuid(query('--query-gpu=index,uuid,memory.used,utilization.gpu'),
                         query('--query-compute-apps=gpu_uuid'), preference)
    except (subprocess.SubprocessError, OSError, ValueError):
        return []


def pci_index(inventory, uuid):
    devices = [(index, device, bus)
               for index, device, bus in (tuple(part.strip() for part in line.split(','))
                                          for line in inventory.splitlines())]
    order = sorted(devices, key=lambda row: row[2].lower())
    if [int(row[0]) for row in order] != list(range(len(order))):
        raise ValueError('NVML indices and PCI bus order disagree')
    matches = [index for index, device, _ in order if uuid == device]
    if len(matches) != 1:
        raise ValueError(f'Cannot map locked GPU {uuid} to a unique PCI index')
    return matches[0]


@contextmanager
def lease_job(status_file, preference):
    locks = BASE / 'gpu_dispatch_locks'
    locks.mkdir(parents=True, exist_ok=True)
    state(status_file, 'WAITING_FOR_GPU', preferred_indices=preference)
    while True:
        for uuid in available(preference):
            with (locks / f'{uuid}.lock').open('a') as lease:
                try:
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                time.sleep(SETTLE_S)
                if uuid in available(preference):
                    yield uuid, lease.fileno()
                    return
        time.sleep(POLL_S)


def rrr_args(name, mode):
    return [sys.executable, '-u', str(RELEASE / 'level5_dev_handoff.py'), mode,
            '--role', name.removeprefix('rrr_'), '--model', MODEL, '--checkout', str(RELEASE / 'judge'),
            '--dev-manifest', str(RELEASE / 'math_l5_dev64.json'),
            '--support-manifest', str(RELEASE / 'math_l5_support120.json'),
            '--support-run', str(OLD / 'math_l5_support'), '--results', str(OLD), '--out', str(OUT / name),
            '--matrix-root', str(BASE / 'turn24_prefix_matrices' / name)]


def command_for(name):
    if name.startswith('rrr_'):
        return rrr_args(name, 'capture')
    if name == 'peft':
        return [str(PEFT_PY), '-u', str(RELEASE / 'official_peft_parity.py'), '--model', MODEL,
                '--checkout', str(RELEASE / 'judge'), '--results', str(OLD),
                '--dev-manifest', str(RELEASE / 'math_l5_dev64.json'),
                '--support-manifest', str(RELEASE / 'math_l5_support120.json'),
                '--out', str(OUT / name / 'summary.json')]
    if name == 'wave':
        return [sys.executable, '-u', str(RELEASE / 'level5_wave_benchmark.py'),
                '--model', MODEL, '--manifest', str(RELEASE / 'math_l5_dev64.json'),
                '--out', str(OUT / name)]
    return ['bash', str(RELEASE / f'{name}_job.sh'), str(OUT / name)]


def cpu_fit(name):
    job = OUT / name
    record = job / 'cpu_status.json'
    state(record, 'RUNNING')
    with (job / 'cpu.log').open('a') as log:
        env = os.environ | {'CUDA_VISIBLE_DEVICES': '', 'OPENBLAS_NUM_THREADS': '6',
                            'OMP_NUM_THREADS': '6', 'MKL_NUM_THREADS': '6'}
        result = subprocess.run(rrr_args(name, 'fit'), cwd=RELEASE, env=env, stdout=log, stderr=log)
    state(record, 'COMPLETE' if result.returncode == 0 and (job / 'summary.json').is_file() else 'FAILED',
          returncode=result.returncode)


def detach_fit(name):
    session = f'thrift_l5_t24_{name}_cpu'
    exists = subprocess.run(['tmux', 'has-session', '-t', f'={session}'], capture_output=True).returncode == 0
    if not exists and not (OUT / name / 'summary.json').is_file():
        command = shlex.join([sys.executable, '-u', str(Path(__file__).resolve()), 'cpu', name])
        subprocess.run(['tmux', 'new-session', '-d', '-s', session, command], check=True)


def prerequisites(name):
    if name == 'wave':
        return (RELEASE / 'wave.ready').is_file()
    if name in ('logit_psv', 'caa'):
        return (RELEASE / f'{name}_job.sh').is_file()
    if name == 'peft':
        return PEFT_PY.is_file()
    return True


def blocking_preflight(name):
    path = OUT / name / 'preflight.json'
    if name in ('caa', 'logit_psv') and path.is_file():
        data = read_json(path)
        if data.get('status') == 'BLOCKED':
            return data
    return None


def run_job(name, preference):
    job = OUT / name
    job.mkdir(parents=True, exist_ok=True)
    status = job / 'queue_status.json'
    summary = job / ('capture.json' if name.startswith('rrr_') else 'summary.json')
    if summary.is_file():
        if name.startswith('rrr_'):
            detach_fit(name)
        return
    if name.startswith('rrr_'):
        with (job / 'preflight.log').open('w') as log:
            result = subprocess.run(rrr_args(name, 'preflight'), cwd=RELEASE,
                                    env=os.environ | {'CUDA_VISIBLE_DEVICES': ''}, stdout=log, stderr=log)
        if result.returncode != 0:
            state(status, 'FAILED_ARCHIVE_PREFLIGHT', returncode=result.returncode)
            return
    for attempt in (1, 2):
        with lease_job(status, preference) as (uuid, fd):
            cmd = command_for(name)
            uuid_inventory = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,pci.bus_id',
                                                      '--format=csv,noheader'], text=True, timeout=12)
            index = pci_index(uuid_inventory, uuid)
            env = os.environ | {'CUDA_VISIBLE_DEVICES': index, 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID',
                                'THRIFT_LOCKED_GPU_UUID': uuid, 'OPENBLAS_NUM_THREADS': '4',
                                'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4'}
            log_path = job / f'gpu_attempt_{attempt}.log'
            state(status, 'RUNNING', attempt=attempt, gpu_uuid=uuid, cuda_visible_devices=index, command=cmd)
            with log_path.open('a') as log:
                result = subprocess.run(cmd, cwd=RELEASE, env=env, stdout=log, stderr=log, pass_fds=(fd,))
        if result.returncode == 0 or summary.is_file():
            if name.startswith('rrr_') and summary.is_file():
                detach_fit(name)
                state(status, 'CAPTURED_CPU_FIT_TRACKED', gpu_uuid=uuid, returncode=result.returncode)
            else:
                actual = 'COMPLETE' if result.returncode == 0 and summary.is_file() else 'INSPECT_RECEIPT'
                state(status, actual, gpu_uuid=uuid, returncode=result.returncode)
            return
        text = log_path.read_text(errors='replace').lower()
        if attempt != 1 or 'out of memory' not in text or uuid in available(preference):
            state(status, 'FAILED', gpu_uuid=uuid, returncode=result.returncode)
            return
        state(status, 'RETRYING_AFTER_GPU_CONTENTION', gpu_uuid=uuid, returncode=result.returncode)


def run_lane(lane):
    pending = (['rrr_lora', 'rrr_residual', 'peft', 'caa', 'logit_psv'] if lane == 'A' else ['wave'])
    preference = [3, 1, 2, 0] if lane == 'A' else [1, 3, 2, 0]
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f'lane_{lane}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while pending:
            state(OUT / f'lane_{lane}.json', 'QUEUED', pending=pending.copy(), preferred_indices=preference)
            for name in pending.copy():
                blocker = blocking_preflight(name)
                if blocker:
                    state(OUT / name / 'queue_status.json', 'BLOCKED_PREFLIGHT', preflight=blocker)
                elif prerequisites(name):
                    run_job(name, preference)
                else:
                    continue
                pending.remove(name)
            if pending:
                time.sleep(POLL_S)
        state(OUT / f'lane_{lane}.json', 'DISPATCH_FINISHED')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('A', 'B', 'cpu'))
    parser.add_argument('cpu_job', nargs='?', choices=('rrr_lora', 'rrr_residual'))
    args = parser.parse_args()
    if args.mode == 'cpu':
        if args.cpu_job is None:
            parser.error('A named RRR job is required for cpu mode')
        cpu_fit(args.cpu_job)
    else:
        run_lane(args.mode)


if __name__ == '__main__':
    main()
