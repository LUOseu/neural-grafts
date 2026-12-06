import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT/'locked_turn29'
SPEC = importlib.util.spec_from_file_location('master_ledger',RELEASE/'build_master_ledger.py')
ledger = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ledger)


def test_hash_verifier_detects_mutated_input(tmp_path):
    source = tmp_path/'receipt.json'
    source.write_text('{}')
    checksum = hashlib.sha256(source.read_bytes()).hexdigest()
    assert ledger.Evidence(tmp_path).load('receipt.json',checksum)=={}
    source.write_text('{"changed":1}')
    with pytest.raises(ValueError, match='SHA-256 mismatch'):
        ledger.Evidence(tmp_path).load('receipt.json',checksum)


def test_reproducible_seal_preserves_missing_cost_and_distinct_bank_scope():
    result = ledger.build(ROOT)
    disk = json.loads((RELEASE/'MASTER_LEDGER_TURN33.json').read_text())
    assert result==disk
    assert ledger.render(result)==(RELEASE/'MASTER_LEDGER_TURN33.md').read_text()
    assert set(result['math_llama']['native'])=={'1','4','8','20'}
    assert result['math_llama']['readout']['k4']['measured_online_gpu_h'] is None
    assert all(r['same_gpu_first_plus_suffix_gpu_h'] is None
               for r in result['math_qwen_track2']['groups']['gpu0'].values())
    assert len(result['cross_task_countdown']['factorial19'])==19
    assert result['cross_task_gsm8k_formatting']['strict_hidden_rescues_already_numerically_correct']==4
