import pytest

from math_pilot_dispatch import decision, eligible_gpu, parse_inventory


def test_free_memory_is_not_sufficient_when_compute_pid_exists():
    inventory = parse_inventory('0, GPU-a, 200\n3, GPU-z, 30\n--\nGPU-z\n')
    assert eligible_gpu(inventory, 3) is None
    assert eligible_gpu(inventory, 0) == 'GPU-a'
    assert eligible_gpu(inventory, 2) is None


@pytest.mark.parametrize('value', ['', '3, GPU-z, 30', '3, GPU-z, 30\n--\nUNKNOWN\n',
                                    '3, GPU-z, unknown\n--\n'])
def test_unverified_gpu_state_is_rejected(value):
    with pytest.raises(ValueError):
        parse_inventory(value)


def test_scheduler_preserves_remote_owner_for_ambiguous_and_partial_states():
    assert decision('MISSING') == 'REISSUE_SAME_ATTEMPT'
    assert decision('SSH_UNAVAILABLE') == 'KEEP_OWNER'
    assert decision('ACTIVE') == 'KEEP_OWNER'
    assert decision('OOM_PARTIAL') == 'RESUME_SAME_HOST'
    assert decision('OOM_EMPTY') == 'RESELECT_IF_NO_SAVED_OWNER'
    assert decision('SUCCESS') == 'COMPLETE'
    assert decision('INCOMPLETE') == 'FAILED'


def test_uncertain_launch_keeps_the_owner_and_attempt_id(tmp_path, monkeypatch):
    import math_pilot_dispatch as dispatcher
    from formal_discovery import read_json

    options = {'bks': (['runner', '{out}'], [3]), 'a6000': (['runner', '{out}'], [3])}
    touched = []
    responses = iter(['MISSING', None, None, 'ACTIVE', 'SUCCESS'])

    def fake_ssh(host, args):
        touched.append((host, args[0], args[1]))
        return next(responses)

    monkeypatch.setattr(dispatcher, 'ssh', fake_ssh)
    monkeypatch.setattr(dispatcher, 'candidates', lambda *args: (
        [('bks', 3, 'GPU-b'), ('a6000', 3, 'GPU-a')], {}))
    monkeypatch.setattr(dispatcher.time, 'sleep', lambda _: None)
    assert dispatcher.run(tmp_path, options, .001) == 0
    log = read_json(tmp_path/'dispatch.json')
    assert log['state'] == 'COMPLETE' and log['attempts'] == 1
    assert {host for host, _, _ in touched} == {'bks'}
    assert len({attempt for _, _, attempt in touched}) == 1


def test_partial_oom_resume_pins_host_even_after_empty_oom(tmp_path, monkeypatch):
    import math_pilot_dispatch as dispatcher
    from formal_discovery import read_json

    options = {'bks': (['runner', '{out}'], [1, 3]), 'a6000': (['runner', '{out}'], [3])}
    pinned_values, launches = [], []
    replies = iter(['MISSING', 'OOM_PARTIAL', 'MISSING', 'OOM_EMPTY', 'MISSING', 'SUCCESS'])

    def fake_ssh(host, args):
        assert host == 'bks'
        if args[0] == 'launch':
            launches.append(args[1])
        return next(replies)

    def fake_candidates(_, pinned, failure):
        pinned_values.append(pinned)
        return [('bks', 1, 'GPU-b')], {}

    monkeypatch.setattr(dispatcher, 'ssh', fake_ssh)
    monkeypatch.setattr(dispatcher, 'candidates', fake_candidates)
    monkeypatch.setattr(dispatcher.time, 'sleep', lambda _: None)
    assert dispatcher.run(tmp_path, options, .001) == 0
    final = read_json(tmp_path/'dispatch.json')
    assert final['pinned_after_partial'] == 'bks'
    assert pinned_values == [None, None, 'bks', 'bks', 'bks', 'bks']
    assert len(set(launches)) == 3


def test_remote_rechecks_compute_process_list_then_addresses_selected_gpu(tmp_path):
    import os
    from pathlib import Path
    import shutil
    import subprocess

    source = Path(__file__).resolve().parents[1] / 'math_pilot_remote.sh'
    home, commands = tmp_path/'home', tmp_path/'bin'
    remote = home/'thrift_method_sprint/math_pilot_v1'
    out = home/'thrift_method_sprint/results/math_l35_pilot'
    remote.mkdir(parents=True)
    commands.mkdir()
    shutil.copy(source, remote/'math_pilot_remote.sh')

    def tool(name, source):
        script = commands/name
        script.write_text('#!/usr/bin/env bash\n' + source)
        script.chmod(0o755)

    tool('nvidia-smi', """
case "$*" in
    *--query-gpu=uuid,memory.used*) echo 'GPU-demo, 1';;
    *--query-compute-apps=gpu_uuid*) if [ "${TEST_OCCUPIED:-}" ]; then echo GPU-demo; fi;;
    *) exit 2;;
esac
""")
    tool('tmux', """
if [ "$1" = has-session ]; then exit 1; fi
if [ "$1" = new-session ]; then bash -c "${!#}"; else exit 2; fi
""")
    tool('flock', 'exit 0')
    tool('pilot', """
test "$CUDA_VISIBLE_DEVICES" = GPU-demo
printf '{"status":"COMPLETE"}\n' > "$1/progress.json"
printf '{"test_fixture":true}\n' > "$1/summary.json"
""")
    env = {**os.environ, 'HOME': str(home), 'PATH': f'{commands}:{os.environ["PATH"]}'}
    command = ['bash', str(remote/'math_pilot_remote.sh')]
    occupied = subprocess.check_output(
        [*command, 'launch', 'abcd', 'a6000', '3', 'GPU-demo', 'pilot', '{out}'],
        env={**env, 'TEST_OCCUPIED': '1'}, text=True).strip()
    assert occupied == 'BUSY'
    assert not (out/'summary.json').exists()

    subprocess.check_output([*command, 'launch', 'dcba', 'a6000', '3', 'GPU-demo', 'pilot', '{out}'],
                            env=env, text=True)
    completed = subprocess.check_output([*command, 'status', 'dcba'], env=env, text=True).strip()
    assert completed == 'SUCCESS'
    assert (out/'summary.json').exists()
