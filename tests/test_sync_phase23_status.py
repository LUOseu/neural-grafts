import json
from pathlib import Path
from subprocess import CompletedProcess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sync_phase23_status import poll


def test_failure_preserves_latest_verified_queue_status(tmp_path):
    first = {'time': '2026-12-02T14:00:00+00:00', 'stage': 'WAITING_FOR_SEED2861', 'current': None, 'jobs': {}}
    assert not poll(tmp_path, lambda: CompletedProcess([], 0, json.dumps(first), ''))
    assert not poll(tmp_path, lambda: CompletedProcess([], 255, '', 'banner timeout'))
    assert json.loads((tmp_path / 'status.json').read_text()) == first
    health = json.loads((tmp_path / 'sync_health.json').read_text())
    assert health['reachable'] is False
    assert health['last_remote_time'] == first['time']


def test_terminal_queue_state_finishes_polling(tmp_path):
    done = {'time': '2026-12-02T15:00:00+00:00', 'stage': 'COMPLETE', 'current': None, 'jobs': {}}
    assert poll(tmp_path, lambda: CompletedProcess([], 0, json.dumps(done), ''))


def test_mirror_falls_back_to_working_route_and_keeps_retrying_terminal_transfer(tmp_path):
    from sync_phase23_status import Mirror

    calls = []
    done = {'time': '2026-12-03T14:00:00+00:00', 'stage': 'COMPLETE', 'current': None, 'jobs': {}}
    transfers = iter((24, 0))

    def remote(command, timeout=20):
        calls.append(command)
        if command[0] == 'rsync':
            return CompletedProcess(command, next(transfers), '', 'vanished')
        if 'ProxyCommand=none' in command:
            return CompletedProcess(command, 255, '', 'direct timeout')
        return CompletedProcess(command, 0, json.dumps(done), '')

    mirror = Mirror('phase23', runner=remote, routes=('direct', 'configured'))
    assert not mirror.poll(tmp_path)
    assert json.loads((tmp_path / 'status.json').read_text()) == done
    assert json.loads((tmp_path / 'sync_health.json').read_text())['route'] == 'configured'
    assert mirror.poll(tmp_path)
    assert len(calls) == 5
    assert 'ProxyCommand=none' not in calls[-1]
