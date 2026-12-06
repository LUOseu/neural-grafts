#!/usr/bin/env python3
"""Wait for the locked factorial gate before starting the remaining A6000 replications."""

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from formal_discovery import atomic_json, read_json


FOLLOWUPS = ('qwen7b_countdown_seed2', 'mistral7b_countdown_seed2861', 'qwen7b_gsm8k_seed2861')
REQUIRED_CONTRASTS = ('versus_best_pure_weight', 'versus_base_1x20', 'versus_archived_base_k50')


def clears_gate(result):
    contrasts = result.get('interior_gate_contrasts', {})
    return all(contrasts.get(key, {}).get('accuracy_delta_pp', 0) > 0 for key in REQUIRED_CONTRASTS)


def idle_gpu():
    result = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'], text=True)
    for line in reversed(result.splitlines()):
        index, used = (int(x.strip()) for x in line.split(','))
        if index not in (2, 3) or used >= 500:
            continue
        task = {2: 'countdown', 3: 'gsm8k'}[index]
        zero_shot = subprocess.run(['tmux', 'has-session', '-t', f'=thrift_zero_shot_{task}'],
                                   capture_output=True)
        if zero_shot.returncode != 0:
            return index
    return None


def run(args):
    status = args.results / 'status.json'
    atomic_json(status, {'state': 'WAITING_FOR_LOCKED_PRIMARY'})
    while not args.primary.is_file():
        time.sleep(45)
    primary = read_json(args.primary)
    recipe = primary['recipe']
    if not recipe:
        atomic_json(status, {'state': 'PRIMARY_GATE_NOT_MET', 'verdict_sha256': primary['verdict_sha256']})
        return
    rule = recipe['rule']
    states = {}
    for name in FOLLOWUPS:
        target = args.results / name
        if (target / 'summary.json').is_file():
            states[name] = {'state': 'COMPLETE'}
            continue
        source = args.phase / name
        while True:
            phase = read_json(args.phase / 'status.json')
            source_status = phase.get('jobs', {}).get(name, {}).get('status')
            if source_status == 'FAILED':
                states[name] = {'state': 'BLOCKED_FORMAL_SOURCE_FAILED'}
                break
            if source_status == 'COMPLETE' and (source / 'serving/summary.json').is_file():
                states[name] = {'state': 'WAITING_FOR_GPU'}
                gpu = idle_gpu()
                if gpu is not None:
                    break
            else:
                states[name] = {'state': 'WAITING_FOR_FORMAL_SOURCE'}
            atomic_json(status, {'state': 'PENDING', 'rule': rule, 'jobs': states})
            time.sleep(45)
        if states[name]['state'] == 'BLOCKED_FORMAL_SOURCE_FAILED':
            continue
        target.mkdir(exist_ok=True)
        states[name] = {'state': 'RUNNING', 'gpu': gpu}
        atomic_json(status, {'state': 'RUNNING', 'rule': rule, 'jobs': states})
        runner = Path(__file__).with_name('blackbox_factorial.py')
        with (target / 'runner.log').open('a') as log:
            result = subprocess.run([sys.executable, '-u', str(runner), '--source', str(source), '--out', str(target),
                                     '--recipe-rule', rule, '--recipe-temperature', str(recipe['temperature']),
                                     '--recipe-weight', recipe['weight_rule']], env=os.environ | {'CUDA_VISIBLE_DEVICES': str(gpu)},
                                    stdout=log, stderr=subprocess.STDOUT)
        done = result.returncode == 0 and (target / 'summary.json').is_file()
        states[name] = {'state': 'COMPLETE' if done else 'FAILED', 'return_code': result.returncode}
        atomic_json(status, {'state': 'RUNNING', 'rule': rule, 'jobs': states})
    atomic_json(status, {'state': 'FINISHED', 'rule': rule, 'jobs': states})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('primary', 'phase', 'results'):
        parser.add_argument(f'--{field}', type=Path, required=True)
    args = parser.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)
    with (args.results / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == '__main__':
    main()
