#!/usr/bin/env python3
"""Run the Phase 2/3 A6000 follow-ups after the original formal run finishes."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from formal_discovery import atomic_json, read_json
from phase23_wave_release import WAVE_JOB, verify_release


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def jobs(source, out, checkout):
    def campaign(name, task, model, split, seed):
        run = out / name
        return (name, [
            ('sharded', ['formal_discovery.py', 'run', '--run-dir', str(run), '--split', str(split),
                         '--model', model, '--official-checkout', str(checkout), '--seed', str(seed), '--task', task]),
            ('single', ['formal_serving.py', 'run', '--run-dir', str(run), '--max-num-seqs', '96']),
        ], run / 'serving/summary.json')

    qwen = '/home/share/Qwen2.5-7B-Instruct'
    mistral = '/home/share/Mistral-7B-Instruct-v0.3'
    original = source / 'run_seed2861'
    countdown = source / 'formal_split_seed2861.json'
    gsm8k = Path(__file__).resolve().with_name('phase23_gsm8k_split_seed2861.json')
    phase2 = out / 'source_phase2'
    wave = out / WAVE_JOB
    return [
        ('adaptive_stopping', [('single', ['phase2_stopping.py', '--run-dir', str(original), '--out',
                                          str(phase2 / 'stopping'), '--online'])], phase2 / 'stopping/online_k50_esc.json'),
        ('corp_1x', [('single', ['phase2_corp.py', '--run-dir', str(original), '--out', str(phase2 / 'corp')])],
         phase2 / 'corp/summary.json'),
        campaign('qwen7b_countdown_seed2', 'countdown', qwen, countdown, 2),
        campaign('mistral7b_countdown_seed2861', 'countdown', mistral, countdown, 2861),
        campaign('qwen7b_gsm8k_seed2861', 'gsm8k', qwen, gsm8k, 2861),
        (WAVE_JOB, [('single', ['phase3_two_wave.py', 'run', '--contract',
            str(original / 'contract.json'), '--split', str(original / 'split.json'), '--out', str(wave),
            '--seed', '7351', '--wave1', '32', '--wave2', '32'])], wave / 'summary.json'),
    ]


def formal_finished(source):
    summary = source / 'run_seed2861/serving/summary.json'
    log = source / 'formal_seed2861.log'
    if not summary.exists() or not log.exists() or 'FORMAL_SERVING_DONE' not in log.read_text().splitlines():
        return False
    result = read_json(summary)
    return not result['missing_arms'] and len(result['completed_arms']) == 8


def free_gpu(interval):
    while True:
        result = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'],
                                text=True, capture_output=True)
        if not result.returncode:
            for line in result.stdout.splitlines():
                gpu, used = line.split(',')
                if int(used.strip()) < 500:
                    return gpu.strip()
        time.sleep(interval)


def complete_output(path):
    if not path.exists():
        return False
    data = read_json(path)
    if path.parent.name == 'serving':
        return not data['missing_arms'] and len(data['completed_arms']) == 8
    if path.parent.name == WAVE_JOB:
        arms = data.get('arms', {})
        for name in ('static', 'adaptive'):
            measured = arms.get(name, {}).get('tandem10_exact', {})
            vote = measured.get('vote_identity', {})
            if measured.get('k') != 10 or not vote.get('checked') or vote.get('flips') != 0:
                return False
        return (data.get('status') == 'COMPLETE' and data.get('schema_version') == 2
                and data.get('evidence_kind') == 'gpu_measurement' and 'test_tandem10_adaptive_minus_static' in data)
    return True


def run(args, scheduled):
    args.out.mkdir(parents=True, exist_ok=True)
    status = args.out / 'status.json'
    with (args.out / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        records = read_json(status).get('jobs', {}) if status.exists() else {}
        def save(stage, current=None):
            atomic_json(status, {'time': timestamp(), 'stage': stage, 'current': current, 'jobs': records})

        save('WAITING_FOR_SEED2861')
        while not formal_finished(args.source):
            if subprocess.run(['tmux', 'has-session', '-t', '=thrift7b_formal'], capture_output=True).returncode:
                # The producer can write its final files between the two checks.
                if formal_finished(args.source):
                    break
                save('BLOCKED_SEED2861_EXITED')
                return 1
            time.sleep(args.poll)
            save('WAITING_FOR_SEED2861')

        common = os.environ | {'OMP_NUM_THREADS': '4', 'VLLM_ENABLE_V1_MULTIPROCESSING': '0'}
        for name, steps, output in scheduled:
            if records.get(name, {}).get('status') == 'COMPLETE' and complete_output(output):
                continue
            if name == WAVE_JOB:
                try:
                    verify_release(Path(__file__).resolve().parent)
                except (OSError, ValueError) as exc:
                    records[name] = {'status': 'FAILED', 'error': str(exc), 'ended': timestamp()}
                    save('BLOCKED_WAVE_RELEASE', name)
                    continue
            records[name] = {'status': 'RUNNING', 'started': timestamp(), 'output': str(output)}
            save('RUNNING', name)
            with (args.out / f'{name}.log').open('a', buffering=1) as log:
                for mode, command in steps:
                    env = common.copy()
                    if mode == 'single':
                        save('WAITING_FOR_GPU', name)
                        env['CUDA_VISIBLE_DEVICES'] = free_gpu(args.poll)
                    else:
                        env.pop('CUDA_VISIBLE_DEVICES', None)
                    save('RUNNING', name)
                    print(f'{timestamp()} {mode} {command}', file=log, flush=True)
                    result = subprocess.run([sys.executable, '-u', *command], cwd=Path(__file__).resolve().parent,
                                            stdout=log, stderr=subprocess.STDOUT, env=env)
                    if result.returncode:
                        break
            records[name].update(status='COMPLETE' if result.returncode == 0 and complete_output(output) else 'FAILED',
                                 exit_code=result.returncode, ended=timestamp())
            save('RUNNING')
        failed = any(row['status'] == 'FAILED' for row in records.values())
        save('COMPLETE_WITH_FAILURES' if failed else 'COMPLETE')
        return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=lambda path: Path(path).resolve())
    parser.add_argument('--out', required=True, type=lambda path: Path(path).resolve())
    parser.add_argument('--checkout', type=Path, default=Path.home() / 'fpt_work/third_party/NeuralThickets')
    parser.add_argument('--poll', type=int, default=30)
    parser.add_argument('--plan', action='store_true')
    args = parser.parse_args()
    scheduled = jobs(args.source, args.out, args.checkout.resolve())
    if args.plan:
        print(json.dumps(scheduled, indent=2, default=str))
        return
    sys.exit(run(args, scheduled))


if __name__ == '__main__':
    main()
