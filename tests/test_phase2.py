import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from phase2_stopping import Policy, calibration, complete_ballots, online, replay
from phase2_corp import compatibility_weights, evaluate_radius, merged_weights, worker_apply, worker_exact_equal


def ledger(sequences):
    return {'k': len(sequences[0]), 'questions': [{'q': q} for q in range(len(sequences))],
            'decoded_rows': [dict(q=q, member=i, answer=a, correct=a == 'a', tokens=2, prompt_tokens=4)
                             for q, seq in enumerate(sequences) for i, a in enumerate(seq)]}


def test_esc_uses_unanimous_window_even_if_prefix_disagrees():
    w = complete_ballots(ledger(['bababbaaab']), 10)
    report = replay(w, Policy('esc', 3, 3))
    assert report['questions'][0]['calls'] == 9
    assert report['questions'][0]['answer'] == 'a'
    assert report['answer_disagreements_vs_full'] == 1


def test_beta_discards_empty_answers_and_calibration_retains_full_quality():
    w = complete_ballots(ledger([['', '', 'a', 'a', 'a', 'a', 'a', 'a', 'b', 'b']]), 10)
    report = replay(w, Policy('ac_beta', .95, 1))
    assert report['questions'][0]['calls'] == 6
    tuned = calibration(w, .01)
    assert set(tuned) == {'ac_beta', 'esc'}
    assert all(value['dev']['accuracy_pct'] == 100 for value in tuned.values())


def test_replay_rejects_duplicate_or_missing_ballots():
    f = ledger(['aaa'])
    f['decoded_rows'][2] = f['decoded_rows'][1]
    with pytest.raises(ValueError, match='duplicate'):
        complete_ballots(f, 3)


def test_live_and_replay_agree_on_frozen_mock_policy():
    data = ledger(['aabbbb', 'bbbbaa'])

    class Runtime:
        split = {'test': [None, None]}

        def generate(self, split, assignments, **kwargs):
            mapping = {(r['member'], r['q']): r for r in data['decoded_rows']}
            return [mapping[i] for i in assignments]

    policy = Policy('esc', 2, 2)
    report = online(Runtime(), 6, .3, 2, policy)
    assert report['online']['mean_calls'] == 2
    assert report['audit']['omitted_calls'] == 8
    assert report['audit']['answer_disagreements_vs_full'] == 1


def test_corp_compatibility_weights_and_direction_norm():
    d = np.array([[1., 0.], [.8, .1], [0., 1.]])
    rewards = [.7, .7, .6]
    proposed = np.exp(np.array(rewards) * 5)
    first = (proposed / proposed.sum()) @ d
    dots = d @ first
    squares = (d ** 2).sum(axis=1)
    w, diagnostics = compatibility_weights(rewards, dots, squares, first @ first, 5, 1., 1.)
    assert np.isclose(w.sum(), 1)
    assert w[1] > w[2]
    assert diagnostics['alignment'][0] > diagnostics['alignment'][2]
    np.testing.assert_array_equal(merged_weights(np.ones(2), [d[0], d[1]], [.5, .5], 2), [2.8, 1.1])


def test_corp_restores_and_validates_weights_after_decoder_failure():
    calls = []

    class Runtime:
        snapshot = {'n_tensors': 2}
        split = {'test': [None]}

        def rpc(self, method, *args):
            calls.append(method)
            if method == worker_apply:
                return {'changed_tensors': 2}
            if method == 'ts_restore_base':
                return {'restored': 2}
            assert method == worker_exact_equal
            return {'equal': True}

        def generate(self, *_args, **_kwargs):
            raise RuntimeError('decode failed')

    from formal_serving import Arm
    with pytest.raises(RuntimeError, match='decode failed'):
        evaluate_radius(Runtime(), 'test', Arm('x', (None,), (1,), (0,), 0., 0), 1, [[10, .1]], [1.], 1.)
    assert calls == [worker_apply, 'ts_restore_base', worker_exact_equal]
