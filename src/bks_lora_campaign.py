#!/usr/bin/env python3
"""Run the BKS low-rank Countdown campaigns on the frozen formal panel."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from formal_discovery import atomic_json, digest, read_json


FROZEN_SPLIT = '411f024554a010e7ad78cd24f270ee9fa123d8dd2ede6d9f4c5cf4a0ffe93a17'
QWEN = '/data/share/model_weight/qwen/Qwen2.5-7B-Instruct'
LLAMA = '/data1/dhz/Model/Meta-Llama-3.1-8B-Instruct'


def now():
    return datetime.now(timezone.utc).isoformat()


def plan(args):
    jobs = []
    for name, model in (('qwen_countdown_seed2861', QWEN), ('llama_countdown_seed2861', LLAMA)):
        run = args.out / name
        jobs.extend([
            (f'{name}/discovery', [0, 1], ['formal_lora_discovery.py', 'run', '--run-dir', str(run),
                '--split', str(args.split), '--model', model, '--official-checkout', str(args.checkout),
                '--gpus', '0', '1', '--seed', '2861'], run / 'discovery.json'),
            (f'{name}/serving', [0], ['formal_lora_serving.py', 'run', '--run-dir', str(run),
                '--mixed-width', '2', '--ingress-batch', '16', '--base-exact-chunk', '4'],
                run / 'serving/summary.json'),
        ])
    source = args.out / 'qwen_countdown_seed2861'
    for gpu, seed in enumerate((4401, 7351)):
        run = args.out / f'paired_rank8_seed{seed}'
        jobs.append((run.name, [gpu], ['formal_lora_ablations.py', 'run', '--source-run', str(source),
                    '--out', str(run), '--search-seed', str(seed)], run / 'summary.json'))
    return jobs


def wait_for_gpus(gpus):
    while True:
        report = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'],
                                capture_output=True, text=True)
        if report.returncode == 0:
            memory = {int(fields[0]): int(fields[1]) for fields in
                      (line.split(',') for line in report.stdout.splitlines())}
            if all(memory.get(i, 500) < 500 for i in gpus):
                return
        time.sleep(30)


def run(args, jobs):
    if digest(args.split) != FROZEN_SPLIT:
        raise ValueError('BKS launch requires the original formal_split_seed2861.json bytes')
    args.out.mkdir(parents=True, exist_ok=True)
    status = args.out / 'status.json'
    with (args.out / 'campaign.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        records = read_json(status).get('jobs', {}) if status.exists() else {}
        def save(stage, current=None):
            atomic_json(status, {'time': now(), 'stage': stage, 'current': current, 'jobs': records})

        home = Path(__file__).resolve().parent
        ablations = []
        for name, gpus, command, result in jobs:
            if records.get(name, {}).get('status') == 'COMPLETE' and result.is_file():
                continue
            save('WAITING_FOR_GPU', name)
            wait_for_gpus(gpus)
            records[name] = {'status': 'RUNNING', 'started': now(), 'gpus': gpus, 'result': str(result)}
            save('RUNNING', name)
            env = os.environ | {'OMP_NUM_THREADS': '4', 'VLLM_USE_V1': '0'}
            if len(gpus) == 1:
                env['CUDA_VISIBLE_DEVICES'] = str(gpus[0])
            else:
                env.pop('CUDA_VISIBLE_DEVICES', None)
            with (args.out / f'{name.replace("/", "_")}.log').open('a', buffering=1) as log:
                print(f'{now()} {command}', file=log, flush=True)
                task = subprocess.Popen([sys.executable, '-u', *command], cwd=home, env=env,
                                        stdout=log, stderr=subprocess.STDOUT)
                if name.startswith('paired_rank8_'):
                    ablations.append((name, result, task))
                    continue
                code = task.wait()
            passed = code == 0 and result.is_file()
            records[name].update(status='COMPLETE' if passed else 'FAILED', exit_code=code, ended=now())
            if not passed:
                save('FAILED', name)
                return 1

        for name, result, task in ablations:
            code = task.wait()
            passed = code == 0 and result.is_file()
            records[name].update(status='COMPLETE' if passed else 'FAILED', exit_code=code, ended=now())
            save('RUNNING')
        failed = any(item['status'] == 'FAILED' for item in records.values())
        save('COMPLETE_WITH_FAILURES' if failed else 'COMPLETE')
        return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=lambda path: Path(path).resolve())
    parser.add_argument('--split', required=True, type=lambda path: Path(path).resolve())
    parser.add_argument('--checkout', required=True, type=lambda path: Path(path).resolve())
    parser.add_argument('--plan', action='store_true')
    args = parser.parse_args()
    jobs = plan(args)
    if args.plan:
        print(json.dumps(jobs, default=str, indent=2))
    else:
        sys.exit(run(args, jobs))


if __name__ == '__main__':
    main()
