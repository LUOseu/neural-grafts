import os
from pathlib import Path
import subprocess
import sys

import pytest


QUEUE = Path(__file__).resolve().parents[1] / 'queue_level5_dev_v5.sh'


def run_preflight(root, role='residual', gpu='1'):
    fake_bin = root / 'bin'
    env = os.environ | {'HOME': str(root), 'PATH': f"{fake_bin}:{os.environ['PATH']}"}
    return subprocess.run(['bash', str(QUEUE), role, gpu, '--preflight-only'],
                          env=env, capture_output=True, text=True, timeout=10)


@pytest.fixture
def staged(tmp_path):
    root = tmp_path / 'home'
    main = root / 'thrift_method_sprint'
    release = main / 'level5_dev_v5'
    release.mkdir(parents=True)
    (release / 'level5_v2_reuse_check.py').write_text(
        'import json,sys\nfrom pathlib import Path\n'
        'Path(sys.argv[sys.argv.index("--out")+1]).write_text(json.dumps({"verified": True}))\n')
    conda = root / 'miniforge3' / 'envs' / 'fpt' / 'bin'
    conda.mkdir(parents=True)
    (conda / 'python').symlink_to(Path(sys.executable))
    bin_ = root / 'bin'
    bin_.mkdir()
    for name in ('flock', 'nvidia-smi', 'tmux'):
        fake = bin_ / name
        fake.write_text('#!/bin/sh\nprintf "Unexpected GPU command: %s\n" "$0" >&2\nexit 93\n')
        fake.chmod(0o755)
    results = main / 'results'
    diagnostic = results / 'level5_dev' / 'kl_diagnostic'
    diagnostic.mkdir(parents=True)
    (diagnostic / 'summary.json').write_text('{"status":"COMPLETE"}')
    predecessor = results / 'level5_dev_v4' / 'residual'
    predecessor.mkdir(parents=True)
    (predecessor / 'queue_status.json').write_text('{"status":"BLOCKED_CALIBRATION"}')
    (predecessor / 'progress.json').write_text('{"status":"BLOCKED_CALIBRATION"}')
    factors = predecessor / 'teacher_frozen.npz'
    factors.write_bytes(b'fixture')
    import hashlib
    checksum = hashlib.sha256(factors.read_bytes()).hexdigest()
    (predecessor / 'teacher_fit.json').write_text('{"teacher_sha256":"' + checksum + '"}')
    (predecessor / 'teacher_audit.json').write_text('{"teacher_sha256":"' + checksum + '"}')
    return root, results, predecessor


def test_preflight_uses_frozen_readonly_source_without_a_gpu(staged):
    root, results, predecessor = staged
    result = run_preflight(root)
    assert result.returncode == 0, result.stderr
    assert 'Unexpected GPU command' not in result.stderr
    assert (results / 'level5_dev_v5' / 'residual' / 'v1_reuse_verified.json').is_file()
    assert not (results / 'level5_dev_v5' / 'residual' / 'queue_status.json').exists()
    assert (predecessor / 'teacher_frozen.npz').read_bytes() == b'fixture'


@pytest.mark.parametrize('bad', ['free', 'audit_hash', 'not_terminal'])
def test_preflight_fails_closed_for_unverified_predecessor(staged, bad):
    root, results, predecessor = staged
    if bad == 'free':
        (predecessor / 'free' / 'deep').mkdir(parents=True)
    elif bad == 'audit_hash':
        (predecessor / 'teacher_audit.json').write_text('{"teacher_sha256":"different"}')
    else:
        (predecessor / 'progress.json').write_text('{"status":"RUNNING"}')
    assert run_preflight(root).returncode == 4
    assert not (results / 'level5_dev_v5' / 'residual' / 'v1_reuse_verified.json').exists()


@pytest.mark.parametrize('role,gpu', [('residual', '1'), ('lora', '3')])
def test_real_launch_cli_preserves_role_and_hardware_binding(staged, role, gpu):
    root, results, predecessor = staged
    fake_bin = root / 'bin'
    release = root / 'thrift_method_sprint' / 'level5_dev_v5'
    if role == 'lora':
        predecessor.rename(predecessor.with_name('lora'))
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
        'import json, os, sys\nfrom pathlib import Path\n'
        'out = Path(sys.argv[sys.argv.index("--out")+1])\n'
        'out.joinpath("summary.json").write_text(json.dumps({"status":"COMPLETE",'
        '"argv":sys.argv,"device":os.environ["CUDA_VISIBLE_DEVICES"]}))\n')
    env = os.environ | {'HOME': str(root), 'PATH': f"{fake_bin}:{os.environ['PATH']}"}
    launch = subprocess.run(['bash', str(QUEUE), role, gpu], env=env, capture_output=True,
                            text=True, timeout=10)
    assert launch.returncode == 0, launch.stderr
    import json
    out = results / 'level5_dev_v5' / role
    data = json.loads((out / 'summary.json').read_text())
    assert data['device'] == 'GPU-test-123'
    assert data['argv'][data['argv'].index('--reuse-v4')+1] == str(results / 'level5_dev_v4' / role)
    assert ('--reuse-lora' in data['argv']) == (role == 'lora')
    assert json.loads((out / 'queue_status.json').read_text())['status'] == 'COMPLETE'
