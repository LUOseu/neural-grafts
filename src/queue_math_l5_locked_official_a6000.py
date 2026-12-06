"""Dispatch the frozen official arm on a genuinely idle A6000."""

import argparse
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from formal_discovery import atomic_json, digest, read_json
from locked_math_l5_release import checked_release


BASE = Path.home() / 'thrift_method_sprint'
SOURCE = BASE / 'official_baselines_turn24'
RELEASE = Path(__file__).resolve().parent
INPUTS = RELEASE / 'inputs'
MODEL = '/home/share/Qwen2.5-7B-Instruct'
RANDOPT_MIN_FREE_MIB = 47924  # ceil(46.8 GiB in MiB)
RANDOPT_PREFERENCE = [3, 2, 1, 0]


def randopt_candidates(inventory, compute, pmon, preference):
    compute_uuids = {line.strip() for line in compute.splitlines()}
    occupied_indices = set()
    for line in pmon.splitlines():
        columns = line.split()
        if len(columns) >= 4 and columns[0].isdigit() and columns[1].isdigit():
            if columns[2] != 'G' or columns[-1] != 'Xorg':
                occupied_indices.add(int(columns[0]))
    available = {}
    for line in inventory.splitlines():
        index, uuid, free, utilization = (item.strip() for item in line.split(','))
        index = int(index)
        if (int(free) >= RANDOPT_MIN_FREE_MIB and int(utilization) == 0
                and uuid not in compute_uuids and index not in occupied_indices):
            available[index] = uuid
    return [available[index] for index in preference if index in available]


def randopt_available():
    fmt = '--format=csv,noheader,nounits'
    try:
        inventory = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,uuid,memory.free,utilization.gpu', fmt],
            text=True, timeout=12)
        if not randopt_candidates(inventory, '', '', RANDOPT_PREFERENCE):
            return []
        compute = subprocess.check_output(
            ['nvidia-smi', '--query-compute-apps=gpu_uuid', fmt], text=True, timeout=12)
        pmon = subprocess.check_output(['nvidia-smi', 'pmon', '-c', '1', '-s', 'u'],
                                     text=True, timeout=12)
        return randopt_candidates(inventory, compute, pmon, RANDOPT_PREFERENCE)
    except (OSError, subprocess.SubprocessError, ValueError):
        return []


@contextmanager
def lease_randopt_gpu(record, state):
    locks = BASE / 'gpu_dispatch_locks'
    locks.mkdir(parents=True, exist_ok=True)
    state(record, 'WAITING_FOR_GPU', preferred_indices=RANDOPT_PREFERENCE,
          minimum_free_mib=RANDOPT_MIN_FREE_MIB, external_gpu_processes_allowed=0)
    while True:
        for uuid in randopt_available():
            with (locks / f'{uuid}.lock').open('a') as lease:
                try:
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                time.sleep(5)
                if uuid in randopt_available():
                    yield uuid, lease.fileno()
                    return
        time.sleep(15)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=['randopt', 'logit_psv'])
    parser.add_argument('--expected-freeze-sha256', required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(BASE / 'level5_turn24'))
    from queue_level5_turn24 import lease_job, pci_index, state

    freeze = INPUTS / 'math_l5_locked_protocol_turn29.json'
    test = INPUTS / 'math_l5_locked256_turn29.json'
    support = INPUTS / 'math_l5_support120.json'
    _, spec = checked_release(test, freeze, args.expected_freeze_sha256, args.arm, support=support)
    out = BASE / 'results' / f'math_l5_locked_turn29_{args.arm}'
    out.mkdir(parents=True, exist_ok=True)
    record = out / 'queue_status.json'
    if (out / 'summary.json').exists():
        return
    if (out / 'raw_receipts.jsonl').exists():
        raise RuntimeError('The arm has primary receipts; preserve them for a resume audit')
    if args.arm == 'randopt':
        py = str(Path.home() / 'miniforge3/envs/c1vllm/bin/python')
        script = RELEASE / 'official_randopt_dev.py'
        inner = ['--checkout', str(BASE / 'official_baseline_checkouts/RandOpt'), '--inputs', str(INPUTS),
                 '--support-limit', str(spec['support_count']), '--gpu-memory-utilization', str(spec['gpu_memory_utilization'])]
    else:
        py = str(SOURCE / 'logit_env_fast/bin/python')
        script = RELEASE / 'official_logit_psv_dev.py'
        inner = ['--checkout', str(SOURCE / 'LogitPSV'), '--support', str(support),
                 '--selection-limit', str(spec['support_count']), '--require-author-stack']
    cmd = [py, '-u', str(script), *inner, '--population', str(spec['population']),
           '--dev', str(test), '--dev-limit', str(spec['test_count']), '--model', MODEL,
           '--freeze', str(freeze), '--expected-freeze-sha256', args.expected_freeze_sha256, '--out', str(out)]
    env = os.environ | {'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                         'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'OMP_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4'}
    env.pop('RAY_ADDRESS', None)
    atomic_json(out / 'dispatch_contract.json', {'arm': args.arm, 'freeze_sha256': args.expected_freeze_sha256,
                'implementation_sha256': digest(script), 'dataset_sha256': digest(test), 'argv': cmd})
    state(record, 'CPU_PREFLIGHT')
    with (out / 'preflight.log').open('w') as log:
        result = subprocess.run([*cmd, '--preflight'], env=env | {'CUDA_VISIBLE_DEVICES': ''},
                                stdout=log, stderr=log)
    if result.returncode:
        state(record, 'FAILED_PREFLIGHT', exit_code=result.returncode)
        return
    lease = lease_randopt_gpu(record, state) if args.arm == 'randopt' else lease_job(record, [2,3,1,0])
    with lease as (uuid, fd):
        inventory = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,pci.bus_id',
                                             '--format=csv,noheader'], text=True, timeout=12)
        ordinal = pci_index(inventory, uuid)
        state(record, 'RUNNING', gpu_uuid=uuid, cuda_visible_devices=ordinal)
        with (out / 'worker.log').open('a') as log:
            result = subprocess.run(cmd, env=env | {'CUDA_VISIBLE_DEVICES': ordinal, 'THRIFT_LOCKED_GPU_UUID': uuid},
                                    stdout=log, stderr=log, pass_fds=(fd,))
        summary = out / 'summary.json'
        passed = result.returncode == 0 and summary.is_file() and read_json(summary)['status'] == 'COMPLETE'
        state(record, 'COMPLETE' if passed else 'FAILED', gpu_uuid=uuid, exit_code=result.returncode)


if __name__ == '__main__':
    main()
