import numpy as np
import pytest

from dense_prefix_kl import measure_banks, measured_teacher_kl, summarize_positions
from level5_teachers import measured_teacher_kl as reference
from test_intervention_runtime import tiny_runtime


def test_summarize_reports_question_weighting_and_a_tail():
    rows = [
        {'q': 0, 'position': 0, 'kl': 0., 'entropy': .1, 'argmax_flip': False},
        {'q': 0, 'position': 2, 'kl': 2., 'entropy': .2, 'argmax_flip': True},
        {'q': 1, 'position': 1, 'kl': 2., 'entropy': .3, 'argmax_flip': False},
    ]
    out = summarize_positions(rows, temperature=.6, diagnostics=True)
    assert out['base_to_deep_kl'] == 1.5
    assert out['argmax_flips'] == 1
    assert out['tail']['max'] == 2.
    assert out['tail']['top_1_pct_mass_share'] == .5
    assert len(out['position_rows']) == 3


def test_streaming_matches_full_reference_at_uneven_question_counts():
    runtime = tiny_runtime()
    prompts = [(0, [5, 6, 7], [0, 1, 3]), (1, [3, 2], [1])]
    action = {'steering': {0: np.full(16, .5)}}
    streamed = measured_teacher_kl(runtime, 'support', prompts, action, row_chunk=2, diagnostics=True)
    old = reference(runtime, 'support', prompts, action)
    assert streamed['base_to_deep_kl'] == pytest.approx(old['base_to_deep_kl'], abs=2e-7)
    assert streamed['argmax_flips'] == old['argmax_flips']
    assert streamed['positions'] == 4
    assert streamed['trunk_forwards'] == 4
    assert [r['position'] for r in streamed['position_rows']] == [0, 1, 3, 1]


def test_zero_forces_recompute_and_shared_banks_reuse_teacher_trunk():
    runtime = tiny_runtime()
    sequence = [5, 6, 7]
    seen = []
    hook = runtime.model.model.register_forward_hook(lambda *args: seen.append(True))
    banks = {'fit': [(0, sequence, [0, 2])], 'audit': [(0, sequence, [1, 3])]}
    result = measure_banks(runtime, 'support', banks, {}, row_chunk=1, diagnostics=True)
    hook.remove()
    assert len(seen) == result['trunk_forwards'] == 2
    assert result['tokens_projected'] == 4  # per condition
    for name in banks:
        metric = result['banks'][name]
        assert metric['base_to_deep_kl'] == 0.
        assert metric['argmax_flips'] == 0
        assert [r['position'] for r in metric['position_rows']] == banks[name][0][2]


def test_projection_cap_and_invalid_prefixes_fail_closed():
    runtime = tiny_runtime()
    for kwargs in ({'row_chunk':33}, {'temperature':0.}):
        with pytest.raises(ValueError):
            measure_banks(runtime, 'support', {'fit': [(0,[2],[0])]}, {}, **kwargs)
    with pytest.raises(ValueError):
        measure_banks(runtime, 'support', {'fit': [(0,[2],[2])]}, {})
