import json
import os
from pathlib import Path
import subprocess
import sys
import time


def test_four_worker_claims_survive_interrupt(tmp_path):
    runner = Path(__file__).resolve().parents[1] / 'formal_discovery.py'
    split = runner.with_name('formal_split_seed2861.json')
    checkout = tmp_path / 'checkout'
    model = tmp_path / 'model'
    model.mkdir()
    (model / 'config.json').write_text('{}')
    (checkout / 'utils').mkdir(parents=True)
    (checkout / 'utils/worker_extn.py').touch()
    (checkout / 'data_handlers').mkdir()
    (checkout / 'data_handlers/countdown.py').write_text('''
SYSTEM_MESSAGE = "system"
USER_TEMPLATE = "{numbers} {target}"
class CountdownHandler:
    def extract_answer_for_voting(self, text, numbers):
        return "a", True, ""
    def is_voted_answer_correct(self, answer, item):
        return True
    def compute_reward(self, text, item):
        return 1
''')
    (tmp_path / 'vllm.py').write_text('''
from types import SimpleNamespace
import time
class SamplingParams:
    def __init__(self, **kwargs):
        pass
class LLM:
    def __init__(self, **kwargs):
        pass
    def get_tokenizer(self):
        return self
    def apply_chat_template(self, *args, **kwargs):
        return "item"
    def generate(self, prompts, *args, **kwargs):
        time.sleep(.05)
        pred = SimpleNamespace(text="a", token_ids=[1,2])
        return [SimpleNamespace(outputs=[pred], prompt_token_ids=[1]) for _ in prompts]
    def collective_rpc(self, method, args):
        return [{"n_tensors": 1, "restored": 1}]
''')
    probe = tmp_path / 'nvidia-smi'
    probe.write_text('#!/bin/sh\necho 0\n')
    probe.chmod(0o755)
    run_dir = tmp_path / 'run'
    env = os.environ | {'PYTHONPATH': str(tmp_path), 'PATH': str(tmp_path) + os.pathsep + os.environ['PATH'],
                        'PYTHONDONTWRITEBYTECODE': '1'}
    command = [sys.executable, str(runner), 'run', '--run-dir', str(run_dir), '--split', str(split),
               '--model', str(model), '--official-checkout', str(checkout), '--population', '20',
               '--keep', '16', '10']
    with subprocess.Popen(command, env=env) as process:
        deadline = time.monotonic() + 8
        checkpoints = []
        while len(checkpoints) < 3 and process.poll() is None and time.monotonic() < deadline:
            time.sleep(.015)
            checkpoints = list((run_dir / 'ballots/s1').glob('*.json'))
        process.terminate()
        process.wait(timeout=8)
    assert len(checkpoints) >= 3
    assert not (run_dir / 'discovery.json').exists()
    cached = {p: p.read_bytes() for p in checkpoints}
    subprocess.run(command, env=env, check=True, timeout=25)
    assert all(path.read_bytes() == content for path, content in cached.items())
    phases = {'s1': 20, 's2': 16, 's3': 10, 'random': 12}
    data = {}
    for phase, count in phases.items():
        data[phase] = [json.loads(p.read_text()) for p in (run_dir / 'ballots' / phase).glob('*.json')]
        assert len({x['id'] for x in data[phase]}) == count
    assert {x['gpu'] for rows in data.values() for x in rows} == {0, 1, 2, 3}
    merged = json.loads((run_dir / 'discovery.json').read_text())
    assert merged['primary']['candidate_question_pairs'] == 1552
    assert merged['random_pool']['candidate_question_pairs'] == 1440
