#!/usr/bin/env python3
"""Mirror formal queue results with SSH failover and separately recorded health."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import time

from formal_discovery import atomic_json, read_json


def bounded(command, timeout=20, env=None):
    with subprocess.Popen(command, start_new_session=True, stdin=subprocess.DEVNULL, env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as task:
        try:
            out, err = task.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(task.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            out, err = task.communicate()
            return subprocess.CompletedProcess(command, 124, out, err or 'SSH external timeout')
    return subprocess.CompletedProcess(command, task.returncode, out, err)


def oab_route_options():
    return ['-o', 'ProxyCommand=none'] if os.environ.get('THRIFT_OAB_DIRECT') == '1' else []


SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', '-o', 'ServerAliveInterval=8',
       '-o', 'ServerAliveCountMax=2']


class Mirror:
    def __init__(self, target, runner=bounded, routes=None):
        self.runner = runner
        self.target = target
        self.host = 'oab-remote' if target == 'phase23' else 'bks@CLUSTER_HOST_REDACTED'
        self.remote = ('thrift_scale7b_phase23/results' if target == 'phase23'
                       else '/data1/bks/thrift_scale7b_bks_formal/results')
        preferred = ('direct', 'configured') if oab_route_options() else ('configured', 'direct')
        self.routes = routes or (preferred if target == 'phase23' else ('bks',))
        self.last_route = None

    def ssh(self, route):
        return SSH + {'direct': ['-o', 'ProxyCommand=none'], 'configured': [], 'bks': ['-p', '10010']}[route]

    def poll(self, destination):
        routes = [self.last_route, *(route for route in self.routes if route != self.last_route)]
        for route in filter(None, routes):
            attempt = self.runner(self.ssh(route) + [self.host, f'cat {self.remote}/status.json'])
            if attempt.returncode == 0:
                destination.mkdir(parents=True, exist_ok=True)
                transfer = self.runner(['rsync', '-az', '--partial-dir=.rsync-partial', '--timeout=35',
                                        '--exclude=/status.json', '--exclude=/queue.lock', '--exclude=/campaign.lock',
                                        '--exclude=adapters/', '--exclude=claims/',
                                        '-e', shlex.join(self.ssh(route)), f'{self.host}:{self.remote}/',
                                        f'{destination}/'], timeout=50)
                self.last_route = route
                return poll(destination, lambda: attempt, route=route, transfer=transfer)
        return poll(destination, lambda: attempt)


def poll(destination, fetch, *, route=None, transfer=None):
    status_path = destination / 'status.json'
    attempt = fetch()
    error = None
    if attempt.returncode == 0:
        try:
            state = json.loads(attempt.stdout)
            if not isinstance(state, dict) or not {'time', 'stage', 'current', 'jobs'} <= state.keys():
                raise ValueError('Unexpected queue status schema')
            atomic_json(status_path, state)
        except ValueError as exc:
            error = str(exc)
    else:
        error = attempt.stderr.strip() or f'SSH exit {attempt.returncode}'
    previous = read_json(status_path) if status_path.exists() else {}
    atomic_json(destination / 'sync_health.json', {
        'observed_at': datetime.now(timezone.utc).isoformat(), 'reachable': error is None,
        'last_remote_time': previous.get('time'), 'error': error, 'route': route,
        'results_sync_exit_code': transfer.returncode if transfer is not None else None,
        'results_sync_error': transfer.stderr.strip() if transfer is not None and transfer.returncode else None,
    })
    return (error is None and (transfer is None or transfer.returncode == 0)
            and previous.get('stage') in ('COMPLETE', 'COMPLETE_WITH_FAILURES', 'FAILED'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', choices=('phase23', 'bks_lora_campaign'), default='phase23')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--interval', type=int, default=60)
    args = parser.parse_args()
    mirror = Mirror(args.target)
    destination = args.out or Path(__file__).resolve().parent / 'gpu_runs' / args.target
    while True:
        if mirror.poll(destination) or args.once:
            return
        time.sleep(args.interval)


if __name__ == '__main__':
    main()
