import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from formal_lora_ablations import paired_exact_greater, paired_interval, run_trial


class FakeRuntime:
    def __init__(self, out):
        self.out = out
        self.calls = []

    def generate(self, panel, assignments, perturbation=None):
        if panel == 'test':
            frozen = json.loads((self.out / 'frozen_rosters.json').read_text())
            assert len(frozen) == 4
            assert all(len(arm['tandem']) == 10 for arm in frozen.values())
        self.calls.append((panel, perturbation, tuple(q for _, q in assignments)))
        seed, _, family, sign = perturbation
        return [{'member': i, 'q': q, 'correct': bool((seed + q + sign) % 7 < 3),
                 'answer': str((seed + q + sign) % 7), 'tokens': 5,
                 'prompt_tokens': 11, 'reward': float((seed + q + sign) % 7 < 3)}
                for i, q in assignments]


def test_paired_trial_keeps_budget_and_all_rosters_frozen_before_test(tmp_path):
    runtime = FakeRuntime(tmp_path)
    result = run_trial(runtime, tmp_path, 4401, 64, 64, 256)
    costs = {arm['discovery']['candidate_question_pairs'] for arm in result['arms'].values()}
    assert costs == {64 * 16 + 42 * 32 + 40 * 72}
    assert all(arm['dev_pool']['mean_candidate_accuracy'] >= 0 for arm in result['arms'].values())
    assert all(arm['test']['tandem']['calls_per_question'] == 10 for arm in result['arms'].values())
    assert len(runtime.calls) == len(set(runtime.calls))
    runtime.calls.clear()
    assert run_trial(runtime, tmp_path, 4401, 64, 64, 256) == result
    assert not runtime.calls
    with pytest.raises(ValueError, match='configuration'):
        run_trial(runtime, tmp_path, 4402, 64, 64, 256)


def test_paired_interval_is_question_conditional():
    p = paired_interval(np.zeros(16), np.ones(16))
    assert p['delta_pp'] == 100
    assert p['ci97_5_pp'] == [100, 100]
    assert p['paired_questions'] == 16
    with pytest.raises(ValueError, match='paired'):
        paired_interval([0], [0, 1])


def test_exact_comparison_keeps_sparse_discordance_visible():
    assert paired_exact_greater([0, 0, 0, 1], [1, 1, 1, 1]) == {
        'gains': 3, 'harms': 0, 'one_sided_exact_p': .125,
    }
