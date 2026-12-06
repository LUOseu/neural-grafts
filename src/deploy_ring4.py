#!/usr/bin/env python3
"""Retry the authorized BKS launch and guarded A6000 queue update on SSH recovery."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shlex
import shutil
import tempfile
import time

from formal_discovery import atomic_json, read_json
from phase23_wave_release import make_manifest
from sync_phase23_status import bounded, oab_route_options


HERE = Path(__file__).resolve().parent
ARCHIVED_JUDGE = HERE.parents[1] / 'handoff_pkg/thrift-anchor-handoff/third_party/NeuralThickets'
SSH = ['ssh', '-o', 'ConnectTimeout=8', '-o', 'ServerAliveInterval=8', '-o', 'ServerAliveCountMax=2']
BKS = SSH + ['-o', 'PreferredAuthentications=password', '-o', 'PubkeyAuthentication=no', '-p', '10010']
OAB = SSH + ['-o', 'BatchMode=yes'] + oab_route_options()
BKS_FILES = ('bks_lora_campaign.py', 'formal_lora_runtime.py', 'formal_lora_discovery.py',
             'formal_lora_serving.py', 'formal_lora_ablations.py', 'formal_discovery.py',
             'formal_serving.py', 'weighted_vote_replay.py', 'speclr_smoke.py', 'formal_split_seed2861.json')
A6000_FILES = ('phase23_queue.py', 'phase3_two_wave.py', 'phase23_wave_release.py')


def execute(args, env, limit):
    result = bounded(args, timeout=limit, env=env)
    if result.returncode:
        raise RuntimeError(f'exit {result.returncode}: {(result.stderr + result.stdout).strip()[-1800:]}')
    return result.stdout.strip()


def upload_frozen_judge(host, folder, env):
    sources = ('data_handlers/base.py', 'data_handlers/countdown.py', 'utils/reward_score/countdown.py')
    with tempfile.TemporaryDirectory() as path:
        staging = Path(path)
        for name in sources:
            target = staging / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ARCHIVED_JUDGE / name, target)
        execute(['rsync', '-az', '--timeout=25', '-e', shlex.join(BKS),
                 f'{staging}/', f'{host}:{folder}/frozen_judge/'], env, 60)


def launch_bks():
    env = os.environ | {'SSH_ASKPASS': str(Path.home() / 'Desktop/OAB/bin/ssh-jump-askpass'),
                        'SSH_ASKPASS_REQUIRE': 'force', 'DISPLAY': 'none'}
    host = 'bks@CLUSTER_HOST_REDACTED'
    folder = 'thrift_scale7b_bks_formal'
    probe = execute(BKS + [host, 'if tmux has-session -t =thrift_bks_formal_lora 2>/dev/null; then echo ALREADY_RUNNING; '
                    'elif test -s /data1/bks/thrift_scale7b_bks_formal/results/status.json; then '
                    'echo EXISTING_RESULTS; else mkdir -p ~/thrift_scale7b_bks_formal/frozen_judge && echo READY; fi'], env, 23)
    if probe != 'READY':
        return probe
    execute(['rsync', '-az', '--timeout=25', '-e', shlex.join(BKS),
             *(str(HERE / f) for f in BKS_FILES), f'{host}:{folder}/'], env, 80)
    upload_frozen_judge(host, folder, env)
    command = r'''
set -eu
cd "$HOME/thrift_scale7b_bks_formal"
if tmux has-session -t =thrift_bks_formal_lora 2>/dev/null; then echo ALREADY_RUNNING; exit 0; fi
out=/data1/bks/thrift_scale7b_bks_formal/results
if [ -s "$out/status.json" ]; then echo EXISTING_RESULTS; exit 0; fi
py=/data1/bks/anaconda3/envs/qwen2.5/bin/python
checkout="$PWD/frozen_judge"
echo "5bb5386ee7575099653161932046cd86027719bb043250289e515a88cf50da5e  $checkout/data_handlers/countdown.py" | sha256sum -c -
touch "$checkout/data_handlers/__init__.py" "$checkout/utils/__init__.py" "$checkout/utils/reward_score/__init__.py"
test -s /data/share/model_weight/qwen/Qwen2.5-7B-Instruct/config.json
test -s /data1/dhz/Model/Meta-Llama-3.1-8B-Instruct/config.json
mkdir -p "$out"
printf '%s\n' "$checkout" > official_checkout.txt
"$py" -B bks_lora_campaign.py --out "$out" --split "$PWD/formal_split_seed2861.json" --checkout "$checkout" --plan > planned_jobs.json
tmux new-session -d -s thrift_bks_formal_lora "$py -u bks_lora_campaign.py --out '$out' --split '$PWD/formal_split_seed2861.json' --checkout '$checkout' > campaign.log 2>&1"
tmux has-session -t =thrift_bks_formal_lora
date -Is
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader
'''
    return execute(BKS + [host, 'bash -c ' + shlex.quote(command)], env, 30)


def reprioritize_a6000():
    host = 'oab-remote'
    with tempfile.TemporaryDirectory() as path:
        staging = Path(path)
        for name in A6000_FILES:
            shutil.copyfile(HERE / name, staging / name.replace('.py', '.next.py'))
        atomic_json(staging / 'phase3_two_wave.release.next.json', make_manifest(HERE))
        execute(['rsync', '-az', '--timeout=25', '-e', shlex.join(OAB),
                 *(str(f) for f in sorted(staging.iterdir())), f'{host}:thrift_scale7b_phase23/'], None, 45)
    command = r'''
set -eu
cd "$HOME/thrift_scale7b_phase23"
py="$HOME/miniforge3/envs/fpt/bin/python"
source="$HOME/thrift_scale7b_formal"
release=$("$py" -B phase23_wave_release.next.py --directory "$PWD" --results "$PWD/results")
if [ "$release" = WAVE_ALREADY_STARTED ]; then
  echo A6000_QUEUE_WAVE_ALREADY_STARTED
  cat results/status.json
  exit 0
fi
printf '%s\n' "$release"
mv phase23_wave_release.next.py phase23_wave_release.py
if cmp -s phase23_queue.next.py phase23_queue.py && tmux has-session -t =thrift7b_phase23 2>/dev/null && [ -f .ring4_priority ]; then
  echo ALREADY_REORDERED
  cat results/status.json
  exit 0
fi
if ! "$py" -B -c 'import json; d=json.load(open("results/status.json")); assert d["stage"] == "WAITING_FOR_SEED2861" and d["current"] is None and not d["jobs"]'; then
  echo A6000_WAVE_V2_READY_PRIORITY_UNCHANGED_QUEUE_STARTED
  cat results/status.json
  exit 0
fi
if grep -q '^FORMAL_SERVING_DONE$' "$source/formal_seed2861.log"; then
  echo A6000_WAVE_V2_READY_PRIORITY_UNCHANGED_BOUNDARY_REACHED
  cat results/status.json
  exit 0
fi
"$py" -B phase23_queue.next.py --source "$source" --out "$PWD/results" --plan > planned_jobs.next.json
if tmux has-session -t =thrift7b_phase23 2>/dev/null; then tmux kill-session -t =thrift7b_phase23; fi
mv phase23_queue.next.py phase23_queue.py
mv planned_jobs.next.json planned_jobs.json
tmux new-session -d -s thrift7b_phase23 "$py -u phase23_queue.py --source '$source' --out '$PWD/results' >> queue.log 2>&1"
tmux has-session -t =thrift7b_phase23
touch .ring4_priority
date -Is
cat "$source/run_seed2861/progress.json"
cat results/status.json
'''
    return execute(OAB + [host, 'bash -c ' + shlex.quote(command)], None, 30)


def fresh_phase23_ssh(path, now=None):
    now = datetime.now(timezone.utc) if now is None else now
    try:
        health = read_json(path)
        observed = datetime.fromisoformat(health['observed_at'])
        return health.get('reachable') is True and 0 <= (now - observed).total_seconds() <= 150
    except (OSError, KeyError, ValueError, TypeError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', choices=('bks', 'a6000'))
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--wait-local-sync', action='store_true',
                        help='For A6000, wait for a fresh positive observation from the existing status sync')
    args = parser.parse_args()
    if args.wait_local_sync and args.target != 'a6000':
        parser.error('--wait-local-sync is only available for A6000')
    callback = launch_bks if args.target == 'bks' else reprioritize_a6000
    status = HERE / f'gpu_runs/ring4_deploy/{args.target}.json'
    attempts = 0
    while True:
        if args.wait_local_sync and not fresh_phase23_ssh(HERE / 'gpu_runs/phase23/sync_health.json'):
            atomic_json(status, {'time': datetime.now(timezone.utc).isoformat(), 'attempts': attempts,
                                 'state': 'WAITING_FOR_VERIFIED_SSH'})
            if args.once:
                return
            time.sleep(20)
            continue
        attempts += 1
        record = {'time': datetime.now(timezone.utc).isoformat(), 'attempts': attempts}
        try:
            detail = callback()
        except RuntimeError as exc:
            atomic_json(status, record | {'state': 'RETRYING', 'error': str(exc)})
            if args.once:
                raise
            time.sleep(45)
            continue
        state = 'UNCHANGED' if detail.startswith(('A6000_QUEUE_', 'EXISTING_RESULTS')) else 'DEPLOYED'
        atomic_json(status, record | {'state': state, 'detail': detail})
        print(detail, flush=True)
        return


if __name__ == '__main__':
    main()
