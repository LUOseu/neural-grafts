#!/usr/bin/env python3
"""Install and verify the queued Phase 3 Tandem-10 release."""

import argparse
import os
from pathlib import Path

from formal_discovery import atomic_json, digest, read_json


WAVE_JOB = 'qwen7b_countdown_two_wave_seed7351'
PROTOCOL = 'tandem10_union_v2'
RUNNER = 'phase3_two_wave.py'
DEPENDENCIES = ('formal_discovery.py', 'formal_serving.py', 'weighted_vote_replay.py')
MARKER = 'phase3_two_wave.release.json'


def make_manifest(directory):
    return {'protocol': PROTOCOL, 'sha256': {name: digest(directory / name) for name in (RUNNER, *DEPENDENCIES)}}


def validate_files(directory, manifest, runner):
    if manifest.get('protocol') != PROTOCOL or set(manifest.get('sha256', ())) != {RUNNER, *DEPENDENCIES}:
        raise ValueError('Invalid Tandem-10 union release manifest')
    for name, expected in manifest['sha256'].items():
        path = directory / (runner if name == RUNNER else name)
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f'2-Wave release hash mismatch for {name}')


def verify_release(directory):
    manifest = read_json(directory / MARKER)
    validate_files(directory, manifest, RUNNER)
    return manifest


def install_release(directory, results):
    next_file = 'phase3_two_wave.next.py'
    pending = read_json(directory / 'phase3_two_wave.release.next.json')
    validate_files(directory, pending, next_file)
    if (directory / MARKER).is_file() and verify_release(directory) == pending:
        return 'WAVE_V2_ALREADY_INSTALLED'
    state = read_json(results / 'status.json')
    if (state.get('current') == WAVE_JOB or WAVE_JOB in state.get('jobs', {})
            or (results / WAVE_JOB / 'contract.json').exists()):
        return 'WAVE_ALREADY_STARTED'
    os.replace(directory / next_file, directory / RUNNER)
    atomic_json(directory / MARKER, pending)
    verify_release(directory)
    return 'WAVE_V2_INSTALLED'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', required=True, type=Path)
    parser.add_argument('--results', required=True, type=Path)
    args = parser.parse_args()
    print(install_release(args.directory, args.results))


if __name__ == '__main__':
    main()
