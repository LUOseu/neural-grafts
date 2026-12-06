from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deploy_ring4 import fresh_phase23_ssh
from formal_discovery import atomic_json
from phase23_queue import complete_output
from phase23_wave_release import DEPENDENCIES, WAVE_JOB, install_release, make_manifest, verify_release


def stage(tmp_path):
    source, remote = tmp_path / 'source', tmp_path / 'remote'
    source.mkdir()
    remote.mkdir()
    for name in DEPENDENCIES:
        (source / name).write_text(name + '\n')
        shutil.copyfile(source / name, remote / name)
    (source / 'phase3_two_wave.py').write_text('new wave\n')
    shutil.copyfile(source / 'phase3_two_wave.py', remote / 'phase3_two_wave.next.py')
    (remote / 'phase3_two_wave.py').write_text('previous wave\n')
    atomic_json(remote / 'phase3_two_wave.release.next.json', make_manifest(source))
    atomic_json(remote / 'results/status.json', {'current': 'corp_1x', 'jobs': {'corp_1x': {'status': 'RUNNING'}}})
    return remote


def test_install_during_another_arms_execution_and_refuse_dependency_drift(tmp_path):
    remote = stage(tmp_path)
    assert install_release(remote, remote / 'results') == 'WAVE_V2_INSTALLED'
    assert verify_release(remote)['protocol'] == 'tandem10_union_v2'
    assert (remote / 'phase3_two_wave.py').read_text() == 'new wave\n'
    (remote / 'formal_serving.py').write_text('drift')
    with pytest.raises(ValueError, match='formal_serving'):
        verify_release(remote)


def test_preserve_running_legacy_wave(tmp_path):
    remote = stage(tmp_path)
    atomic_json(remote / 'results/status.json', {'current': WAVE_JOB, 'jobs': {WAVE_JOB: {'status': 'RUNNING'}}})
    assert install_release(remote, remote / 'results') == 'WAVE_ALREADY_STARTED'
    assert (remote / 'phase3_two_wave.py').read_text() == 'previous wave\n'
    assert not (remote / 'phase3_two_wave.release.json').exists()


def test_phase23_reachability_gate_requires_fresh_positive_observation(tmp_path):
    now = datetime(2026, 12, 2, 14, 30, tzinfo=timezone.utc)
    path = tmp_path / 'health.json'
    assert not fresh_phase23_ssh(path, now)
    atomic_json(path, {'reachable': True, 'observed_at': '2026-12-02T14:00:00+00:00'})
    assert not fresh_phase23_ssh(path, now)
    atomic_json(path, {'reachable': True, 'observed_at': '2026-12-02T14:29:55+00:00'})
    assert fresh_phase23_ssh(path, now)


def test_queue_only_accepts_complete_audited_tandem10_output(tmp_path):
    path = tmp_path / WAVE_JOB / 'summary.json'
    atomic_json(path, {'status': 'COMPLETE', 'arms': {'static': {'terminal_test': {'k': 1}}}})
    assert not complete_output(path)
    arm = {'tandem10_exact': {'k': 10, 'vote_identity': {'checked': True, 'flips': 0}}}
    data = {'status': 'COMPLETE', 'schema_version': 2, 'arms': {'static': arm, 'adaptive': arm},
            'test_tandem10_adaptive_minus_static': {}}
    atomic_json(path, data | {'evidence_kind': 'offline_test_mock'})
    assert not complete_output(path)
    atomic_json(path, data | {'evidence_kind': 'gpu_measurement'})
    assert complete_output(path)
