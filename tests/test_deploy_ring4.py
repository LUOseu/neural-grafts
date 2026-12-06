"""Exercise the frozen judge transfer using the local rsync implementation."""

import subprocess

import deploy_ring4 as deploy


def test_frozen_judge_upload_preserves_package_paths(tmp_path, monkeypatch):
    remote = tmp_path / 'frozen_judge'
    remote.mkdir()

    def transfer(args, env, limit):
        assert args[-1] == 'bks@example:run/frozen_judge/'
        subprocess.run([*args[:3], *args[5:-1], str(remote) + '/'], check=True)

    monkeypatch.setattr(deploy, 'execute', transfer)
    deploy.upload_frozen_judge('bks@example', 'run', {})
    for name in ('data_handlers/base.py', 'data_handlers/countdown.py', 'utils/reward_score/countdown.py'):
        assert (remote / name).read_bytes() == (deploy.ARCHIVED_JUDGE / name).read_bytes()
