import json
from pathlib import Path

import numpy as np
import pytest

from official_caa_controls import build_gate, matched_random, paired_contrast, validate_dev


def arm(values, *, offsets=range(64), label='test'):
    outcomes = [{'source_row_id': f'q{i}', 'normalized_correct': value,
                 'strict_correct': value, 'generated_tokens': 20} for i, value in zip(offsets, values)]
    return {'variant': label, 'outcomes': outcomes, 'question_count': len(outcomes)}


def test_gate_requires_positive_superiority_to_both_controls():
    ids = [f'q{i}' for i in range(64)]
    pos = arm([True] * 12 + [False] * 52, label='caa_l14')
    weak = arm([False] * 64)
    close = arm([True] * 10 + [False] * 54)
    blocked = build_gate(pos, weak, close, ids, {})
    assert blocked['contrasts']['negative']['one_sided_exact_p'] == 2 ** -12
    assert blocked['contrasts']['random']['wins'] == 2
    assert blocked['eligible_for_compiler'] is False
    assert build_gate(pos, weak, weak, ids, {})['eligible_for_compiler'] is True


def test_pairing_refuses_missing_or_reordered_data():
    ids = [f'q{i}' for i in range(64)]
    with pytest.raises(ValueError, match='order'):
        paired_contrast(arm([True] * 64), arm([False] * 64, offsets=reversed(range(64))), ids)
    with pytest.raises(ValueError, match='order'):
        paired_contrast(arm([True] * 64), arm([False] * 63), ids)


def test_random_control_is_reproducible_and_norm_matched():
    target = np.arange(1, 513, dtype=np.float64)
    out = matched_random(target, 107)
    assert np.array_equal(out, matched_random(target, 107))
    assert not np.array_equal(out, matched_random(target, 108))
    assert np.linalg.norm(out) == pytest.approx(np.linalg.norm(target))
    assert abs(np.dot(out, target) / np.linalg.norm(out) / np.linalg.norm(target)) < 0.2
    with pytest.raises(ValueError, match='nonzero'):
        matched_random(np.zeros(8), 107)


def test_validator_accepts_dev_export_only():
    devpath = Path(__file__).resolve().parents[1] / 'math_l5_dev64.json'
    manifest = json.loads(devpath.read_text())
    assert len(validate_dev(manifest)) == 64
    with pytest.raises(ValueError, match='dev-only'):
        validate_dev({**manifest, 'test': []})


def test_native_control_records_token_caps_and_preserves_resume(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import official_caa_controls as controls

    class Tokens(np.ndarray):
        def to(self, device):
            return self

    class Bridge:
        device = 'cpu'
        model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[3, 5]))
        calls = 0

        def __init__(self):
            self.model.generate = self.original

        def original(self, inputs, max_new_tokens):
            self.calls += 1
            return np.concatenate((inputs, np.zeros((1, max_new_tokens), dtype=int)), axis=-1)

        def reset_all(self):
            pass

        def set_add_activations(self, layer, vector):
            assert (layer, vector) == (14, 'test')

        def generate(self, tokens, max_new_tokens):
            self.model.generate(inputs=tokens, max_new_tokens=max_new_tokens)
            return '<|im_start|>assistant\n54<|im_end|>'

    bridge = Bridge()
    monkeypatch.setattr(controls, 'grade', lambda text, row: {'normalized_correct': text == '54',
                                                             'strict_correct': False})
    tokenize = lambda messages: np.array([[1, 7]]).view(Tokens)
    dev = [{'source_row_id': 'q0', 'messages': 'q0'}]
    arm = controls.run_arm(bridge, tokenize, 'test', dev, tmp_path, 'negative')
    assert arm['max_token_truncation_count'] == arm['at_token_cap_count'] == arm['normalized_correct'] == 1
    assert arm['generated_tokens'] == 2048
    assert bridge.model.generate == bridge.original
    assert controls.run_arm(bridge, tokenize, 'test', dev, tmp_path, 'negative') == arm
    assert bridge.calls == 1
