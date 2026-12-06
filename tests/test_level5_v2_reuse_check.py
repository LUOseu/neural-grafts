from pathlib import Path

import pytest

from formal_discovery import atomic_json, digest
from level5_v2_reuse_check import verify_reuse


def inputs(root):
    release = root / 'release'
    release.mkdir()
    for name in ('math_l5_dev64.json', 'math_l5_support120.json', 'level5_rollout.py', 'math_pilot_data.py'):
        (release / name).write_text(name)
    old = root / 'old'
    metadata = {'panel': 'dev', 'action_sha256': 'base', 'seed': 991823, 'slots': 4,
                'per_ticket_cap': 2048, 'temperature': [.6] * 4, 'ingress': 16,
                'manifest_sha256': digest(release / 'math_l5_dev64.json'),
                'runner_sha256': digest(release / 'level5_rollout.py'),
                'judge_sha256': digest(release / 'math_pilot_data.py')}
    for name, kind, cap in (('shared/base_first', 'shared', 8192), ('lora/free/base', 'second', 4096)):
        stage = old / name
        atomic_json(stage / 'contract.json', metadata | {'stage': kind, 'pooled_cap': cap})
        files = {}
        for i in range(16):
            receipt = stage / 'receipts' / f'{i}.json'
            atomic_json(receipt, {'draw': i})
            files[receipt.name] = digest(receipt)
        atomic_json(stage / 'summary.json', {'status': 'COMPLETE', 'receipt_sha256': files,
                  'contract_sha256': digest(stage / 'contract.json')})
    members = [f'psv_{260551 + i}' for i in range(8)]
    atomic_json(old / 'lora/psv_policy.json', {
        'screen_panel': 'support', 'question_ids': list(range(16)), 'candidates': 8,
        'temperature': 0., 'top_k': 4, 'max_tokens': 512, 'selected_members': members[:4],
        'scores': [{'member': member, 'correct': 8 - i} for i, member in enumerate(members)],
        'support_manifest_sha256': digest(release / 'math_l5_support120.json')})
    return old, release


def test_reuse_checks_archive_and_pins_identity(tmp_path):
    old, release = inputs(tmp_path)
    report = verify_reuse(old, release, 'lora')
    assert report['base_second']['receipt_count'] == 16
    assert report['psv']['selected_members'][0] == 'psv_260551'
    assert (old / 'shared/base_first/summary.json').is_file()
    assert 'base_second' not in verify_reuse(old, release, 'residual')


def test_reuse_refuses_tampered_receipts_and_different_runner(tmp_path):
    old, release = inputs(tmp_path)
    path = old / 'lora/free/base/receipts/0.json'
    path.write_text('changed')
    with pytest.raises(ValueError, match='changed receipt'):
        verify_reuse(old, release, 'lora')
    (release / 'level5_rollout.py').write_text('other')
    with pytest.raises(ValueError, match='runner_sha256'):
        verify_reuse(old, release, 'residual')
