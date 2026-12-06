from math import isclose, sqrt

import turn41_merge
from turn41_merge import merge_gate


def _target(n, update, error, changed=0):
    return {'elements': n, 'fp32_delta_rms': update, 'rmse_bf16_rounding': error,
            'changed_elements': changed, 'max_abs_bf16_rounding': error}


def test_gate_uses_element_weighted_norms_and_reports_scopes():
    targets = {
        'model.layers.24.self_attn.q_proj.weight': _target(90, 1.0, .10, 80),
        'model.layers.24.mlp.up_proj.weight': _target(10, .01, .01),
        'model.layers.25.self_attn.q_proj.weight': _target(2, 1.0, .10, 1),
    }
    gate = merge_gate(targets)
    weighted = sqrt((92*.10**2 + 10*.01**2)/(92 + 10*.01**2))
    assert gate['status'] == 'COMPLETE'
    assert isclose(gate['rounding_to_delta_rms'], weighted)
    assert gate['by_projection']['up_proj']['rounding_to_delta_rms'] == 1.
    assert gate['by_layer']['24']['elements'] == 100
    assert gate['changed_elements'] == 81


def test_exact_threshold_and_zero_update_are_blocked():
    key = 'model.layers.24.self_attn.q_proj.weight'
    assert merge_gate({key: _target(1, 1., .20)})['status'] == 'BLOCKED_BF16_ROUNDING'
    result = merge_gate({key: _target(1, 0., 0.)})
    assert result['status'] == 'BLOCKED_BF16_ROUNDING'
    assert result['rounding_to_delta_rms'] is None


def test_rejected_terminal_weights_do_not_publish_bf16_checkpoint(tmp_path, monkeypatch):
    fit = tmp_path/'fit'
    out = tmp_path/'overlay'
    fit.mkdir()
    case = {'model.layers.24.self_attn.q_proj.weight': _target(5, 1., .60)}
    monkeypatch.setattr(turn41_merge, 'verified_fit',
                        lambda *args: ({'fit_summary_sha256': 'anchor'}, {}, fit))

    def staging(base, adapter, out, arm, *, plan_builder, publication_guard):
        publication_guard(case)
        out.mkdir()

    monkeypatch.setattr(turn41_merge, 'staged_overlay', staging)
    assert turn41_merge.run(tmp_path, fit, out, 'math', 'last4') == 3
    ledger = turn41_merge.read_json(fit/'merge_gate.json')
    assert ledger['fit_summary_sha256'] == 'anchor'
    assert ledger['status'] == 'BLOCKED_BF16_ROUNDING'
    assert not out.exists()


def test_smoke_measures_scoped_weights_without_staging_an_overlay(tmp_path, monkeypatch):
    fit = tmp_path/'fit'
    out = tmp_path/'overlay'
    fit.mkdir()
    case = {'model.layers.24.self_attn.q_proj.weight': _target(5, 1., .10)}
    monkeypatch.setattr(turn41_merge, 'verified_fit',
                        lambda *args: ({'fit_summary_sha256': 'anchor'}, {}, fit))

    def staging(base, adapter, out, arm, *, plan_builder, publication_guard):
        assert out is None and publication_guard is None
        return {'targets': case, 'generation_cpu_wall_s': 6.}

    monkeypatch.setattr(turn41_merge, 'staged_overlay', staging)
    assert turn41_merge.run(tmp_path, fit, out, 'math', 'last4', smoke=True) == 0
    result = turn41_merge.read_json(fit/'merge_gate.json')
    assert result['status'] == 'COMPLETE'
    assert result['overlay_published'] is False
    assert not out.exists()
