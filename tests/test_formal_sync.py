import os
from pathlib import Path
import subprocess


SCRIPT = Path(__file__).resolve().parents[1] / 'sync_formal_countdown.sh'


def sync_once(tmp_path, ssh_code, rsync_code, hang=False):
    ssh = tmp_path / 'fake-ssh'
    ssh.write_text(f'#!/bin/sh\nprintf "2026-12-02T22:01:00+08:00\\nRUNNING\\nprogress\\n"\nexit {ssh_code}\n')
    rsync = tmp_path / 'fake-rsync'
    transfer = 'sleep 60' if hang else f'exit {rsync_code}'
    rsync.write_text(f'#!/bin/sh\n{transfer}\n')
    for path in (ssh, rsync):
        path.chmod(0o755)
    out = tmp_path / 'out'
    out.mkdir()
    (out / 'status.txt').write_text('2026-12-02T21:24:36+08:00\nRUNNING\nold-progress\n')
    env = os.environ | {'THRIFT_SYNC_DEST': str(out), 'THRIFT_SYNC_SSH': str(ssh),
                        'THRIFT_SYNC_RSYNC': str(rsync), 'THRIFT_SYNC_TRANSFER_LIMIT': '1'}
    subprocess.run(['bash', str(SCRIPT), '--once'], env=env, timeout=8, check=True)
    return out


def test_vanished_file_does_not_block_fresh_remote_status(tmp_path):
    out = sync_once(tmp_path, ssh_code=0, rsync_code=24)
    assert '2026-12-02T22:01' in (out / 'status.txt').read_text()
    assert 'rsync_exit=24' in (out / 'status.txt').read_text()


def test_transfer_has_outer_deadline(tmp_path):
    out = sync_once(tmp_path, ssh_code=0, rsync_code=0, hang=True)
    assert 'rsync_exit=124' in (out / 'status.txt').read_text()


def test_ssh_failure_reports_old_checkpoint_as_stale(tmp_path):
    out = sync_once(tmp_path, ssh_code=255, rsync_code=0)
    status = (out / 'status.txt').read_text().splitlines()
    assert status[1] == 'UNREACHABLE'
    assert '2026-12-02T21:24:36+08:00' in status
    assert 'old-progress' in status
