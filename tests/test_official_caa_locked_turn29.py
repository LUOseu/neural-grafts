from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pytest

import official_caa_locked_turn29 as run


def freeze_fixture(tmp_path):
    locked = tmp_path/'locked.json'
    locked.write_text(json.dumps({'test': [{'source_row_id': f'q{i}', 'level': 5} for i in range(256)],
                                  'provenance': {'isolated_fixture': True}}))
    freeze = tmp_path/'freeze.json'
    freeze.write_text(json.dumps({'locked_manifest_sha256': run.digest(locked),
                                  'contracts': {'caa': run.CAA_SETTINGS},
                                  'artifact_sha256': {'official_caa_locked_turn29.py': run.digest(run.__file__)}}))
    return locked, freeze


def test_locked_is_never_read_for_wrong_freeze(tmp_path, monkeypatch):
    locked, freeze = freeze_fixture(tmp_path)
    original = run.digest

    def digest(path):
        assert path != locked
        return original(path)

    monkeypatch.setattr(run, 'digest', digest)
    with pytest.raises(ValueError, match='signed freeze'):
        run.frozen_rows(freeze, '0'*64, locked)


def test_valid_freeze_checks_own_artifact_manifest_and_counts(tmp_path):
    locked, freeze = freeze_fixture(tmp_path)
    assert len(run.frozen_rows(freeze, run.digest(freeze), locked)) == 256
    locked.write_text('{}')
    with pytest.raises(ValueError, match='manifest'):
        run.frozen_rows(freeze, run.digest(freeze), locked)


def test_seed_is_63_bit_order_independent_and_stream_specific():
    expected = int.from_bytes(sha256(b'thrift-turn29-caa:2861:locked-q1').digest()[:8], 'big') % (1 << 63)
    assert run.question_seed('locked-q1') == expected
    assert run.question_seed('locked-q1') != run.question_seed('locked-q2')


def test_upstream_generate_signed_arms_and_resume(monkeypatch, tmp_path):
    class Bridge:
        device = 'cpu'

        def __init__(self):
            self.model = SimpleNamespace(generate=self.hf_generate,
                generation_config=SimpleNamespace(eos_token_id=[8], do_sample=True))
            self.calls = []

        def hf_generate(self, *, inputs, top_k, max_new_tokens):
            assert top_k == 1
            self.calls.append((self.action, max_new_tokens))
            return np.concatenate([inputs, [[7, 8]]], axis=-1)

        def generate(self, tokens, *, max_new_tokens):
            self.model.generate(inputs=tokens, top_k=1, max_new_tokens=max_new_tokens)
            return '<|im_start|>assistant\n42<|im_end|>'

        def reset_all(self):
            self.action = None

        def set_add_activations(self, layer, vector):
            assert layer == 14
            self.action = vector

    class Tokens(np.ndarray):
        def to(self, device):
            return self

        def detach(self):
            return self

        def cpu(self):
            return self

    class TensorBridge(Bridge):
        def hf_generate(self, **kwargs):
            return super().hf_generate(**kwargs).view(Tokens)

    torch = SimpleNamespace(manual_seed=lambda seed: seeds.append(seed), cuda=SimpleNamespace(synchronize=lambda: None))
    bridge = TensorBridge()
    monkeypatch.setattr(run, 'grade', lambda reply, row: {'normalized_correct': reply == '42', 'strict_correct': False})
    tok = lambda _: np.array([[0, 1]]).view(Tokens)
    rows = [{'source_row_id': 'q0', 'messages': []}]
    seeds = []
    results = [run.run_arm(bridge, tok, torch, vector, rows, tmp_path, name, 'stable-contract')
               for name, vector in zip(run.CAA_SETTINGS['arms'], (None, 'plus', 'minus'))]
    assert seeds == [run.question_seed('q0')]*3
    assert bridge.calls == [(None, 2048), ('plus', 2048), ('minus', 2048)]
    assert all(row['generated_tokens'] == 2 and row['normalized_correct'] == 1 and row['strict_correct'] == 0
               for row in results)
    assert run.run_arm(bridge, tok, torch, None, rows, tmp_path, 'base', 'stable-contract') == results[0]
    assert len(bridge.calls) == 3
    with pytest.raises(ValueError, match='receipt'):
        run.run_arm(bridge, tok, torch, None, rows, tmp_path, 'base', 'wrong-contract')
