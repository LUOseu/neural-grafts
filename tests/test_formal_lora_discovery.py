import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from formal_discovery import atomic_json
from formal_lora_discovery import prepare, recover_batches
from formal_lora_runtime import LoRARuntime, decode_descriptor


def test_descriptors_keep_candidate_seed_family_and_sign():
    assert decode_descriptor((12, .001), 'gaussian') == (12, .001, 'gaussian', 1)
    assert decode_descriptor((12, .001, 'speclr', -1), 'gaussian') == (12, .001, 'speclr', -1)
    with pytest.raises(ValueError):
        decode_descriptor((12, .001, 'speclr', 0), 'gaussian')


def test_true_mixed_decode_uses_per_item_lora_requests():
    state = {}
    class Engine:
        def generate(self, prompts, settings, lora_request, use_tqdm):
            state.update(prompts=prompts, settings=settings, lora_request=lora_request)
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[index], text=str(index))],
                                    prompt_token_ids=[1, 2]) for index, _ in enumerate(prompts)]

    runtime = object.__new__(LoRARuntime)
    runtime.contract = {'seed': 2861, 'max_tokens': 1024, 'max_loras': 4}
    runtime.split = {'test': [{'numbers': [1, 2]}, {'numbers': [3, 8]}]}
    runtime.prompts = {'test': ['one', 'two']}
    runtime.engine = Engine()
    runtime.sampling = lambda **values: values
    runtime.adapter_request = lambda pert: pert
    runtime.score = lambda text, item: (text, True, 1.0)
    requests = [(1, 1, (7, .001)), (3, 0, (12, .002))]
    rows = runtime.generate_mixed('test', requests, stream=2)
    assert state['prompts'] == ['two', 'one']
    assert state['lora_request'] == [(7, .001), (12, .002)]
    assert [row['member'] for row in rows] == [1, 3]
    assert [row['q'] for row in rows] == [1, 0]
    assert [row['tokens'] for row in rows] == [1, 1]
    assert state['settings'][0]['seed'] == (2861 + 2 * 10**7 + 10**4 + 1) % (2**31)


def test_formal_manifest_freezes_split_and_exact_budgets(tmp_path):
    model = tmp_path / 'model'
    checkout = tmp_path / 'checkout'
    model.mkdir()
    (checkout / 'data_handlers').mkdir(parents=True)
    (model / 'config.json').write_text('{}')
    (checkout / 'data_handlers/countdown.py').touch()
    split = Path(__file__).resolve().parents[1] / 'formal_split_seed2861.json'
    args = SimpleNamespace(run_dir=tmp_path / 'run', split=split, model=model, official_checkout=checkout,
                           seed=2861, population=256, sizes=[16, 48, 120], keep=[128, 48],
                           rank=8, family='gaussian', layer_fraction=.25, gpu_util=.8, max_num_seqs=48,
                           max_model_len=2048, max_loras=4, max_tokens=1024, discovery_width=2)
    manifest = prepare(args)
    assert manifest['primary_pair_budget'] == 11648
    assert manifest['random_pool_size'] == 97
    assert manifest['backend'] == 'vllm_multilora_unmerged'
    assert json.loads((args.run_dir / 'split.json').read_text()) == json.loads(split.read_text())
    assert prepare(args) == manifest
    args.family = 'speclr'
    with pytest.raises(ValueError, match='contract'):
        prepare(args)


def test_completed_batch_recovers_missing_candidate_receipt(tmp_path):
    record_a = {'id': 1, 'rows': [{'q': 0, 'tokens': 4}], 'allocated_gpu_s': 1.25}
    record_b = {'id': 3, 'rows': [{'q': 0, 'tokens': 5}], 'allocated_gpu_s': 1.25}
    atomic_json(tmp_path / 'batches/s1/1_3.json', {'records': [record_a, record_b], 'gpu_s': 2.5})
    atomic_json(tmp_path / 'ballots/s1/000001.json', record_a)
    recover_batches(tmp_path)
    assert json.loads((tmp_path / 'ballots/s1/000003.json').read_text()) == record_b
    atomic_json(tmp_path / 'ballots/s1/000001.json', record_b)
    with pytest.raises(ValueError, match='Conflicting'):
        recover_batches(tmp_path)


def test_two_worker_flow_uses_native_mixed_micro_waves(tmp_path):
    root = Path(__file__).resolve().parents[1]
    for name in ('formal_lora_discovery.py', 'formal_discovery.py', 'speclr_smoke.py'):
        shutil.copyfile(root / name, tmp_path / name)
    (tmp_path / 'formal_lora_runtime.py').write_text('''
class LoRARuntime:
    setup_s = 0.01
    vllm_version = 'mock'
    def __init__(self, contract, split): pass
    def memory_snapshot(self): return {'device_peak_observed_bytes': 12}
    def verify_base(self): return {'base_token_ids_identical': True}
    def generate_mixed(self, split_name, requests):
        return [{'member': slot, 'q': q, 'answer': '10', 'correct': slot % 2 == 0, 'tokens': 5,
                 'prompt_tokens': 7, 'reward': float(slot % 2 == 0)} for slot, q, _ in requests]
''')
    model = tmp_path / 'model'
    model.mkdir()
    (model / 'config.json').write_text('{}')
    checkout = tmp_path / 'checkout'
    (checkout / 'data_handlers').mkdir(parents=True)
    (checkout / 'data_handlers/countdown.py').touch()
    nvidia = tmp_path / 'nvidia-smi'
    nvidia.write_text('#!/bin/sh\nprintf 0\n')
    nvidia.chmod(0o755)
    run = tmp_path / 'run'
    env = dict(os.environ, PATH=f'{tmp_path}:{os.environ["PATH"]}')
    command = [sys.executable, '-B', str(tmp_path / 'formal_lora_discovery.py'), 'run', '--run-dir', str(run),
               '--split', str(root / 'formal_split_seed2861.json'), '--model', str(model),
               '--official-checkout', str(checkout), '--population', '48', '--keep', '44', '40']
    subprocess.run(command, env=env, check=True, timeout=25)
    report = json.loads((run / 'discovery.json').read_text())
    ledgers = [json.loads(p.read_text()) for p in (run / 'batches/s1').glob('*.json')]
    assert len(report['primary']['candidates']) == 40
    assert sum(len(batch['records']) for batch in ledgers) == 48
    assert any(len(batch['records']) > 1 for batch in ledgers)
    for batch in ledgers:
        assert sum(r['allocated_gpu_s'] for r in batch['records']) == pytest.approx(batch['gpu_s'])
