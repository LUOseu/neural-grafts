import json
from pathlib import Path

from formal_discovery import digest
from turn41_smoke_gate import decide


def _candidate(path, *, ratio=0.12, post_kl=(0.006, 0.023), mixed=True):
    path.mkdir()
    contract = {
        'task': 'countdown', 'arm': 'last4', 'rank': 16, 'alpha': 32, 'group_size': 8,
        'support_count': 120, 'steps': 2, 'support_per_step': 1, 'lr': 0.0003,
        'kl_beta': 0.02, 'micro_reuse_updates': 4, 'cap_new_tokens': 1024,
        'named_smoke_questions': ['186', '187'],
        'support_manifest_sha256': digest(Path(__file__).resolve().parents[1] /
            'gpu_runs/method_sprint/turn40_inputs/countdown_support120.json'),
    }
    summary = {'status': 'COMPLETE', 'optimizer_updates': 8, 'rollout_steps': 2, 'rollouts': 16}
    merge = {'status': 'COMPLETE' if ratio < 0.2 else 'BLOCKED_BF16_ROUNDING',
             'rounding_to_delta_rms': ratio}
    (path / 'contract.json').write_text(json.dumps(contract))
    for idx, kl in enumerate(post_kl, 1):
        row = {'step': idx, 'questions': [185 + idx], 'post_update_kl_nats': kl,
               'old_live_values_checked': 4000, 'completion_tokens': 4000,
               'rewards': [0, 0, 0, 0, 1, 1, 1, 1] if mixed else [0] * 8,
               'cap_count': 0, 'mixed_group_count': int(mixed),
               'updates': [{'inner_update': u, 'kl_current_to_reference_nats': kl * 0.8,
                            'grad_norm': 0.02, 'update_s': 1} for u in range(1, 5)]}
        (path / f'step_{idx:03d}.json').write_text(json.dumps(row))
    summary['contract_sha256'] = digest(path / 'contract.json')
    summary['receipt_sha256'] = {f.name: digest(f) for f in path.glob('step_*.json')}
    (path / 'summary.json').write_text(json.dumps(summary))
    merge['fit_summary_sha256'] = digest(path / 'summary.json')
    (path / 'merge_gate.json').write_text(json.dumps(merge))


def test_checked_smoke_support_passes(tmp_path):
    p = tmp_path / 'candidate'
    _candidate(p)
    decision = decide(p, 'countdown', 'last4', 0.0003)
    assert decision['status'] == 'PASS'
    assert decision['post_update_kl_nats'] == [0.006, 0.023]


def test_hard_bf16_gate_never_uses_equal_threshold(tmp_path):
    p = tmp_path / 'candidate'
    _candidate(p, ratio=0.20)
    decision = decide(p, 'countdown', 'last4', 0.0003)
    assert decision['status'] == 'BLOCKED'
    assert 'BF16_ROUNDING' in decision['reasons']


def test_health_gate_rejects_excess_kl_even_with_valid_merge(tmp_path):
    p = tmp_path / 'candidate'
    _candidate(p, post_kl=(0.006, 0.1501))
    assert 'KL_GUARD' in decide(p, 'countdown', 'last4', 0.0003)['reasons']


def test_smoke_cannot_launch_a_different_arm_or_lr(tmp_path):
    p = tmp_path / 'candidate'
    _candidate(p)
    assert 'CONTRACT' in decide(p, 'countdown', 'full', 0.0001)['reasons']


def test_smoke_without_reward_variation_cannot_release_fit(tmp_path):
    p = tmp_path / 'candidate'
    _candidate(p, mixed=False)
    assert 'NO_MIXED_REWARD_GRADIENT' in decide(p, 'countdown', 'last4', 0.0003)['reasons']
