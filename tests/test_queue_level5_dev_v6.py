import hashlib
import json
import os
from pathlib import Path
import subprocess

import pytest

from test_queue_level5_dev_v5 import staged


QUEUE = Path(__file__).resolve().parents[1] / 'queue_level5_dev_v6.sh'


def prepare(staged, audit_hash=True):
    root, results, _ = staged
    release = root / 'thrift_method_sprint' / 'level5_dev_v6'
    release.mkdir()
    (release / 'level5_v2_reuse_check.py').write_text(
        'import sys\nfrom pathlib import Path\n'
        'Path(sys.argv[sys.argv.index("--out")+1]).write_text("{}")\n')
    previous = results / 'level5_dev_v5' / 'residual'
    previous.mkdir(parents=True)
    for name in ('queue_status.json', 'progress.json'):
        (previous / name).write_text('{"status":"BLOCKED_CALIBRATION"}')
    teacher = b'frozen_v5'
    (previous / 'teacher_frozen.npz').write_bytes(teacher)
    sha = hashlib.sha256(teacher).hexdigest()
    (previous / 'teacher_fit.json').write_text(json.dumps({'teacher_sha256': sha}))
    (previous / 'teacher_dense_audit.json').write_text(json.dumps({
        'teacher_sha256': sha if audit_hash else 'bad'}))
    fake_bin = root / 'bin'
    env = os.environ | {'HOME': str(root), 'PATH': f"{fake_bin}:{os.environ['PATH']}"}
    return root, release, previous, env


@pytest.mark.parametrize('audit_hash', [True, False])
def test_fixed_v5_preflight_without_gpu_commands(staged, audit_hash):
    _, _, previous, env = prepare(staged, audit_hash=audit_hash)
    call = subprocess.run(['bash', str(QUEUE), 'residual', '1', '--preflight-only'],
                          env=env, capture_output=True, text=True, timeout=10)
    assert call.returncode == (0 if audit_hash else 4), call.stderr
    assert (previous / 'teacher_frozen.npz').read_bytes() == b'frozen_v5'
    assert 'Unexpected GPU command' not in call.stderr


def test_fixed_v5_driver_arguments(staged):
    root, release, previous, env = prepare(staged)
    fake_bin = root / 'bin'
    for name, script in {
        'flock': 'exit 0',
        'tmux': 'exit 1',
        'sleep': 'exit 0',
        'nvidia-smi': ('case "$*" in *--query-gpu=uuid*) echo GPU-test-123 ;; '
                       '*--query-gpu=memory.used*) echo 15 ;; esac'),
    }.items():
        fake = fake_bin / name
        fake.write_text(f'#!/bin/sh\n{script}\n')
        fake.chmod(0o755)
    (release / 'level5_dev_v5.py').write_text(
        'import json, sys\nfrom pathlib import Path\n'
        'out = Path(sys.argv[sys.argv.index("--out")+1])\n'
        'out.joinpath("summary.json").write_text(json.dumps({"status":"COMPLETE","argv":sys.argv}))\n')
    launch = subprocess.run(['bash', str(QUEUE), 'residual', '1'], env=env, capture_output=True,
                            text=True, timeout=10)
    assert launch.returncode == 0, launch.stderr
    summary = previous.parent.parent / 'level5_dev_v6' / 'residual' / 'summary.json'
    args = json.loads(summary.read_text())['argv']
    assert args[args.index('--positions-per-question')+1] == '64'
    assert args[args.index('--reuse-v5-fixed')+1] == str(previous)
    assert args[args.index('--reuse-v4')+1] == str(previous.parent.parent / 'level5_dev_v4' / 'residual')
