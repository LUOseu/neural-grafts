#!/usr/bin/env python3
"""Single-owner, two-cluster dispatcher for the frozen MATH base pilot."""

import argparse
import fcntl
from datetime import datetime, timezone
from pathlib import Path
import re
import shlex
import subprocess
import time
from uuid import uuid4

from formal_discovery import atomic_json, read_json

HOSTS = {'a6000': ('oab-remote',), 'bks': ('-p', '10010', 'bks@CLUSTER_HOST_REDACTED')}
DEFAULT_OUT = Path(__file__).resolve().parent / 'gpu_runs/method_sprint/math_pilot_dispatch'
REMOTE = 'cd "$HOME/thrift_method_sprint/math_pilot_v1" && '
UUID = re.compile(r'GPU-[a-zA-Z0-9-]+')
FREE_MEMORY_MIB = 500


def parse_inventory(raw):
    parts = raw.strip().splitlines()
    separators = [i for i, line in enumerate(parts) if line == '--']
    if len(separators) not in (1, 2) or not separators[0]:
        raise ValueError('Missing GPU inventory separator')
    first, second = separators if len(separators) == 2 else (separators[0], len(parts))
    gpu_rows = [line.split(',') for line in parts[:first]]
    occupied = set(line.strip() for line in parts[first+1:second] if line.strip())
    reservations = {int(line) for line in parts[second+1:]}
    if not all(UUID.fullmatch(value) for value in occupied):
        raise ValueError('Unverified compute process list')
    result = {}
    for row in gpu_rows:
        if len(row) != 3:
            raise ValueError('Invalid GPU inventory row')
        index, uuid, memory = (value.strip() for value in row)
        if not UUID.fullmatch(uuid) or int(index) in result:
            raise ValueError('Invalid or duplicate GPU identity')
        result[int(index)] = {'uuid': uuid, 'memory': int(memory),
                              'reserved': int(index) in reservations, 'busy': uuid in occupied}
    if occupied - {gpu['uuid'] for gpu in result.values()}:
        raise ValueError('Compute process list disagrees with physical GPU inventory')
    return result


def eligible_gpu(inventory, index):
    gpu = inventory.get(index)
    if gpu and not gpu['busy'] and not gpu['reserved'] and 0 <= gpu['memory'] < FREE_MEMORY_MIB:
        return gpu['uuid']
    return None


def decision(state):
    return {'MISSING': 'REISSUE_SAME_ATTEMPT', 'ACTIVE': 'KEEP_OWNER', 'SSH_UNAVAILABLE': 'KEEP_OWNER',
            'BUSY': 'RESELECT_IF_NO_SAVED_OWNER', 'OOM_EMPTY': 'RESELECT_IF_NO_SAVED_OWNER',
            'OOM_PARTIAL': 'RESUME_SAME_HOST', 'SUCCESS': 'COMPLETE',
            'INCOMPLETE': 'FAILED', 'FAILED': 'FAILED'}[state]


def ssh(host, args):
    command = REMOTE + shlex.join(['bash', 'math_pilot_remote.sh', *args])
    try:
        result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8',
                                 '-o', 'ServerAliveInterval=5', '-o', 'ServerAliveCountMax=2',
                                 *HOSTS[host], command], text=True, capture_output=True, timeout=25)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def candidates(nodes, pinned=None, last_failure=None):
    hits, snapshots = [], {}
    for host, (_, indexes) in nodes.items():
        if pinned is not None and host != pinned:
            continue
        response = ssh(host, ['probe', host])
        try:
            inventory = parse_inventory(response or '')
        except ValueError:
            snapshots[host] = {'status': 'UNVERIFIED'}
            continue
        snapshots[host] = inventory
        for gpu in sorted(indexes):
            uuid = eligible_gpu(inventory, gpu)
            if uuid:
                hits.append((host, gpu, uuid))
    if last_failure:
        hits.sort(key=lambda hit: (hit[0], hit[1]) == (last_failure['host'], last_failure['gpu']))
    return hits, snapshots


def run(out, nodes, poll):
    status = out / 'dispatch.json'
    prior = read_json(status) if status.is_file() else {}
    owner, pinned = prior.get('owner'), prior.get('pinned_after_partial')
    tries, failure = prior.get('attempts', 0), prior.get('last_failure')
    stable = set()

    def save(state, **extra):
        atomic_json(status, dict(state=state, owner=owner, pinned_after_partial=pinned, attempts=tries,
                                last_failure=failure, updated_utc=datetime.now(timezone.utc).isoformat(), **extra))

    if prior.get('state') in ('COMPLETE', 'FAILED'):
        return int(prior['state'] == 'FAILED')
    while True:
        if owner is None:
            hits, snapshots = candidates(nodes, pinned, failure)
            ready = next((item for item in hits if item in stable), None)
            stable = set(hits)
            if not ready:
                save('WAITING_FOR_GPU', gpu_inventory=snapshots)
                time.sleep(poll)
                continue
            host, gpu, uuid = ready
            owner = {'host': host, 'gpu': gpu, 'uuid': uuid, 'id': uuid4().hex}
            tries += 1
            save('DISPATCHING')
        host, gpu, uuid, ident = (owner[field] for field in ('host', 'gpu', 'uuid', 'id'))
        remote = ssh(host, ['status', ident]) or 'SSH_UNAVAILABLE'
        if remote == 'MISSING':
            remote = ssh(host, ['launch', ident, host, str(gpu), uuid, *nodes[host][0]]) or 'SSH_UNAVAILABLE'
        try:
            next_step = decision(remote)
        except KeyError:
            save('WAITING_FOR_REMOTE_STATUS', remote_status=remote)
            time.sleep(poll)
            continue
        if next_step in ('COMPLETE', 'FAILED'):
            save(next_step, remote_status=remote)
            return int(next_step == 'FAILED')
        if next_step in ('RESELECT_IF_NO_SAVED_OWNER', 'RESUME_SAME_HOST'):
            failure = owner | {'reason': remote}
            if next_step == 'RESUME_SAME_HOST':
                pinned = host
            owner, stable = None, set()
            save('WAITING_FOR_GPU', remote_status=remote)
        else:
            save('ACTIVE' if remote == 'ACTIVE' else 'WAITING_FOR_REMOTE_STATUS', remote_status=remote)
        time.sleep(poll)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local-out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--poll', type=float, default=30)
    for host in HOSTS:
        parser.add_argument(f'--{host}-cmd', required=True)
        parser.add_argument(f'--{host}-gpus', type=int, nargs='+', default=([1, 3] if host == 'bks' else [3]))
    args = parser.parse_args()
    if args.local_out.resolve() != DEFAULT_OUT.resolve():
        parser.error('This pilot uses one canonical local dispatch journal to prevent split ownership.')
    if args.poll <= 0 or not (set(args.a6000_gpus) <= {0, 1, 2, 3} and set(args.bks_gpus) <= {1, 2, 3}):
        parser.error('Invalid poll interval or GPU choice. BKS GPU0 is reserved for formal work.')
    nodes = {host: (shlex.split(getattr(args, f'{host}_cmd')), getattr(args, f'{host}_gpus')) for host in HOSTS}
    if not all('{out}' in command for command, _ in nodes.values()):
        parser.error('Both worker commands require the {out} destination as a separate argument.')
    # A single durable journal and guard preserve ownership across process restarts.
    DEFAULT_OUT.parent.mkdir(parents=True, exist_ok=True)
    with DEFAULT_OUT.with_suffix('.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        args.local_out.mkdir(parents=True, exist_ok=True)
        contract = args.local_out / 'dispatch_contract.json'
        frozen = {'commands_and_devices': {host: [cmd, idx] for host, (cmd, idx) in nodes.items()}}
        if contract.is_file() and read_json(contract) != frozen:
            raise ValueError('Cross-host dispatch already has a frozen command and device allowlist')
        atomic_json(contract, frozen)
        raise SystemExit(run(args.local_out, nodes, args.poll))


if __name__ == '__main__':
    main()
