import json
import subprocess
from pathlib import Path

from test_queue_level5_dev_v5 import staged
from test_queue_level5_dev_v6 import prepare


QUEUE = Path(__file__).resolve().parents[1] / 'queue_level5_dev_v7.sh'


def test_v7_keeps_v4_direction_with_dense_refit(staged):
    root, _, previous, env = prepare(staged)
    launch_root = root / 'thrift_method_sprint' / 'level5_dev_v7'
    launch_root.mkdir()
    (launch_root / 'level5_v2_reuse_check.py').write_text(
        'import sys\nfrom pathlib import Path\n'
        'Path(sys.argv[sys.argv.index("--out")+1]).write_text("{}")\n')
    results = previous.parent.parent
    dense = results / 'level5_dev_v6' / 'residual'
    dense.mkdir(parents=True)
    for name in ('queue_status.json', 'progress.json'):
        (dense / name).write_text('{"status":"BLOCKED_CALIBRATION"}')
    sha = json.loads((previous / 'teacher_fit.json').read_text())['teacher_sha256']
    (dense / 'teacher_dense_audit.json').write_text(json.dumps({'teacher_sha256': sha}))
    for name, script in {
        'flock': 'exit 0', 'tmux': 'exit 1', 'sleep': 'exit 0',
        'nvidia-smi': ('case "$*" in *--query-gpu=uuid*) echo GPU-test-123 ;; '
                       '*--query-gpu=memory.used*) echo 15 ;; esac'),
    }.items():
        fake = root / 'bin' / name
        fake.write_text(f'#!/bin/sh\n{script}\n')
        fake.chmod(0o755)
    (launch_root / 'level5_dev_v5.py').write_text(
        'import json, sys\nfrom pathlib import Path\n'
        'out = Path(sys.argv[sys.argv.index("--out")+1])\n'
        'out.joinpath("summary.json").write_text(json.dumps({"status":"COMPLETE","argv":sys.argv}))\n')
    launch = subprocess.run(['bash', str(QUEUE), 'residual', '1'], env=env, capture_output=True,
                            text=True, timeout=10)
    assert launch.returncode == 0, launch.stderr
    summary = results / 'level5_dev_v7' / 'residual' / 'summary.json'
    args = json.loads(summary.read_text())['argv']
    assert args[args.index('--positions-per-question')+1] == '64'
    assert '--reuse-v5-fixed' not in args
    assert args[args.index('--reuse-v4')+1] == str(results / 'level5_dev_v4' / 'residual')
