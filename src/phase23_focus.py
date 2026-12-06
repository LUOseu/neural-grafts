#!/usr/bin/env python3
"""Keep the live K50 AC-beta receipt, then prioritize same-panel GSM8K and Mistral."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from formal_discovery import atomic_json, digest, read_json

AC_NAME = 'online_k50_ac_beta.json'
DEFERRED = ('corp_1x', 'qwen7b_countdown_two_wave_seed7351')
GPU = '0'


def now():
    return datetime.now(timezone.utc).isoformat()


def validated_ac_receipt(source, results, runner):
    folder = results/'source_phase2/stopping'
    path = folder/AC_NAME
    if not path.exists():
        return None
    receipt = read_json(path)
    policy_path = folder/'policy_k50.json'
    frozen = read_json(policy_path)
    n = len(read_json(source/'split.json')['test'])
    frozen_temp = read_json(source/'serving/calibration.json')['50']['selected_temperature']
    if (n != 256 or frozen['k'] != 50 or frozen['split_sha256'] != digest(source/'split.json')
            or frozen['runner_sha256'] != digest(runner)
            or frozen['formal_serving_settings_sha256'] != digest(source/'serving/settings.json')
            or receipt['policy_sha256'] != digest(policy_path) or receipt['k'] != 50
            or receipt['temperature'] != frozen_temp or receipt['ingress'] != 16
            or receipt['policy'] != frozen['frozen_on_dev']['ac_beta']['policy']):
        raise ValueError('K50 AC receipt does not match its frozen split and policy')
    observed, tail = receipt['online_ballots'], receipt['audit']['rows']
    identities = Counter((r['q'], r['member']) for r in observed+tail)
    expected = {(q, k) for q in range(n) for k in range(50)}
    questions = receipt['online']['questions']
    counts = Counter(r['q'] for r in observed)
    if (set(identities) != expected or any(v != 1 for v in identities.values())
            or [r['q'] for r in questions] != list(range(n))
            or any(r['calls'] != counts[r['q']] or not 1 <= r['calls'] <= 50 for r in questions)
            or receipt['audit']['omitted_calls'] != len(tail)
            or any(not math.isfinite(v) or v < 0 for v in (
                receipt['online']['allocated_gpu_s'], receipt['audit']['allocated_gpu_s']))):
        raise ValueError('K50 AC receipt lacks the complete ordered 256 × 50 online and audit ballots')
    return {'receipt': str(path), 'sha256': digest(path), 'policy_sha256': digest(policy_path),
            'questions': n, 'certified_ballot_coverage': len(identities),
            'accuracy_pct': receipt['online'].get('accuracy_pct'),
            'allocated_gpu_s': receipt['online']['allocated_gpu_s'],
            'mean_calls': receipt['online'].get('mean_calls')}


def build_plan(source, results, original, checkout):
    model_specs = (
        ('qwen7b_gsm8k_seed2861', 'gsm8k', '/home/share/Qwen2.5-7B-Instruct',
         original/'phase23_gsm8k_split_seed2861.json'),
        ('mistral7b_countdown_seed2861', 'countdown', '/home/share/Mistral-7B-Instruct-v0.3',
         source/'formal_split_seed2861.json'))
    base_jobs, formal_jobs = [], []
    for name, task, model, split in model_specs:
        out = results/name
        discovery_args = ['--run-dir', str(out), '--split', str(split), '--model', model,
                          '--task', task, '--official-checkout', str(checkout), '--seed', '2861',
                          '--gpus', GPU]
        setup = ['formal_discovery.py','run',*discovery_args,'--prepare-only']
        serve = ['formal_serving.py','run','--run-dir',str(out),'--max-num-seqs','96']
        base_jobs.append((name+'_base', [setup, [*serve,'--base-pair-only']], out/'serving/base_focus.json'))
        formal_jobs.append((name, [['formal_discovery.py','run',*discovery_args], serve], out/'serving/summary.json'))
    return [*base_jobs, *formal_jobs]


def proc_identity(pid, original, script):
    proc = Path('/proc')/str(pid)
    try:
        status = (proc/'stat').read_text().rsplit(')',1)[-1].split()
        cmd = [os.fsdecode(x) for x in (proc/'cmdline').read_bytes().split(b'\0') if x]
        cwd = (proc/'cwd').resolve()
    except (OSError, IndexError):
        return None
    if not cmd or status[0] == 'Z' or cwd != original.resolve() or script not in cmd:
        return None
    return int(status[1]), int(status[19])


def handoff(args, proof):
    marker = args.results/'focus_handoff.json'
    if marker.is_file() and read_json(marker).get('state') == 'ACTIVE':
        if read_json(marker)['kept_ac_receipt']['sha256'] != proof['sha256']:
            raise ValueError('Preserved K50 AC-beta receipt changed after handoff')
        return
    state_path = args.results/'status.json'
    old = proc_identity(args.coordinator_pid, args.original, 'phase23_queue.py')
    child = proc_identity(args.online_pid, args.original, 'phase2_stopping.py')
    if old is None or child is None or child[0] != args.coordinator_pid:
        raise RuntimeError('Original phase23 coordinator or online PID changed; original queue left in place')
    os.kill(args.coordinator_pid, signal.SIGSTOP)
    try:
        state = read_json(state_path)
        if (state.get('current') != 'adaptive_stopping'
                or proc_identity(args.coordinator_pid, args.original, 'phase23_queue.py') != old
                or proc_identity(args.online_pid, args.original, 'phase2_stopping.py') != child):
            raise RuntimeError('Queue advanced during handoff; original queue left in place')
        online_esc = args.results/'source_phase2/stopping/online_k50_esc.json'
        snapshot = {'state': 'ACTIVATING', 'time': now(), 'kept_ac_receipt': proof,
                    'online_esc': 'RECEIPT_PRESENT' if online_esc.is_file() else 'DEFERRED',
                    'offline_esc': 'replay_k50_batched.json and replay_k50_exact.json',
                    'original_queue_status': state}
        atomic_json(marker, snapshot)
        os.kill(args.online_pid, signal.SIGTERM)
        # Request termination before resuming the stopped parent so it cannot advance its old plan.
        os.kill(args.coordinator_pid, signal.SIGTERM)
    finally:
        try:
            os.kill(args.coordinator_pid, signal.SIGCONT)
        except ProcessLookupError:
            pass
    atomic_json(marker, snapshot | {'state':'ACTIVE'})


def wait_for_gpu(args):
    while True:
        memory = subprocess.check_output(['nvidia-smi','--id='+GPU,'--query-gpu=memory.used',
                                                       '--format=csv,noheader,nounits'], text=True)
        if int(memory.strip()) < 500:
            time.sleep(8)
            confirmed = subprocess.check_output(['nvidia-smi','--id='+GPU,'--query-gpu=memory.used',
                                                                '--format=csv,noheader,nounits'], text=True)
            if int(confirmed.strip()) < 500:
                return
        time.sleep(args.poll)


def is_memory_collision(log_path, offset):
    with log_path.open('rb') as log:
        log.seek(offset)
        evidence = log.read().decode(errors='replace').lower()
    return any(indicator in evidence for indicator in (
        'outofmemoryerror', 'cuda out of memory', 'no available memory for the cache blocks', 'free memory on device'))


def run_step(args, name, command, output, records, status):
    log_path = args.results/f'{name}.log'
    attempt = 0
    while True:
        status('WAITING_FOR_GPU', name)
        wait_for_gpu(args)
        attempt += 1
        prior = records.get(name, {}).get('memory_retries', 0)
        records[name] = {'status': 'RUNNING', 'started': now(), 'gpu': int(GPU), 'output': str(output),
                         'memory_retries': prior, 'step_attempt': attempt}
        status('RUNNING', name)
        offset = log_path.stat().st_size if log_path.exists() else 0
        with log_path.open('a', buffering=1) as log:
            print(now(), command, file=log, flush=True)
            completed = subprocess.run([sys.executable, '-u', *command],
                env=os.environ | {'CUDA_VISIBLE_DEVICES': GPU, 'OMP_NUM_THREADS': '4',
                                  'VLLM_ENABLE_V1_MULTIPROCESSING': '0'},
                cwd=Path(__file__).resolve().parent, stdout=log, stderr=subprocess.STDOUT)
        if not completed.returncode or not is_memory_collision(log_path, offset):
            return completed
        records[name].update(status='RETRYING_AFTER_OOM', memory_retries=prior+1, exit_code=completed.returncode)
        status('WAITING_FOR_GPU', name)
        time.sleep(args.poll)

def run(args, plan):
    args.results.mkdir(parents=True,exist_ok=True)
    marker = args.results/'focus_handoff.json'
    with (args.results/'focus_handoff.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            proof = validated_ac_receipt(args.source/'run_seed2861',args.results,args.original/'phase2_stopping.py')
            if proof is not None:
                break
            atomic_json(marker, {'state':'WAITING_FOR_COMPLETE_K50_AC_BETA','time':now(),
                                 'online_pid':args.online_pid,'next_jobs':[j[0] for j in plan]})
            time.sleep(args.poll)
        handoff(args,proof)
        snapshot = read_json(marker)
        with (args.results/'queue.lock').open('a') as queue_lock:
            fcntl.flock(queue_lock,fcntl.LOCK_EX)
            path = args.results/'status.json'
            records = read_json(path)['jobs']
            records.update(adaptive_stopping=records['adaptive_stopping'] | {
                'status':'COMPLETE' if snapshot['online_esc']=='RECEIPT_PRESENT' else 'COMPLETE_WITH_DEFERRED_ONLINE_ESC',
                'output':proof['receipt'],'retained_receipt_sha256':proof['sha256'],
                'locked_test_questions':proof['questions'],'ended':now()})
            for name in DEFERRED:
                records.setdefault(name, {'status':'DEFERRED','reason':'Focus GSM8K and Mistral anchors'})
            def status(stage,current=None):
                atomic_json(path, {'time':now(),'stage':stage,'current':current,'jobs':records})
            for name, steps, output in plan:
                if records.get(name,{}).get('status')=='COMPLETE' and output.is_file():
                    continue
                for command in steps:
                    completed = run_step(args, name, command, output, records, status)
                    if completed.returncode:
                        break
                valid = output.is_file() and (name.endswith('_base') or not read_json(output)['missing_arms'])
                passed = not completed.returncode and valid
                records[name].update(status='COMPLETE' if passed else 'FAILED',exit_code=completed.returncode,ended=now())
                status('RUNNING')
            status('COMPLETE_WITH_FAILURES' if any(r.get('status')=='FAILED' for r in records.values()) else 'COMPLETE')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('source','original','results'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--checkout',type=Path,default=Path.home()/'fpt_work/third_party/NeuralThickets')
    parser.add_argument('--coordinator-pid',type=int,required=True)
    parser.add_argument('--online-pid',type=int,required=True)
    parser.add_argument('--poll',type=float,default=8)
    parser.add_argument('--plan',action='store_true')
    parser.add_argument('--anchors-only',action='store_true')
    args=parser.parse_args()
    plan=build_plan(args.source,args.results,args.original,args.checkout)
    if args.anchors_only:
        plan = [row for row in plan if row[0].endswith('_base')]
    if args.plan:
        import json
        print(json.dumps(plan,default=str,indent=2))
    else:
        run(args,plan)


if __name__ == '__main__':
    main()
