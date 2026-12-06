from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from caa_native_compiler import check_control_gate, kl_block, planned_prefix, support_banks
from caa_native_sampled import plurality, sampled_wrapper


def test_same_prefix_independent_temperature_and_gauge():
    base = np.array([[2., 0., -2.], [0., 1., 0.]])
    teacher = np.array([[1., 2., -2.], [0., 1., 0.]])
    before = kl_block(base, teacher, temperature=1.)
    cold = kl_block(base, teacher, temperature=.6)
    assert before['flips'].tolist() == [True, False]
    assert before['forward'][0] < cold['forward'][0]
    np.testing.assert_allclose(kl_block(base + 17., teacher - 8., temperature=1.)['forward'], before['forward'])
    assert before['forward'][1] == 0.


def test_dense_location_predicts_next_token_using_native_prompt_boundary():
    calls = []

    def upstream(prompt, marker):
        calls.append((list(prompt), list(marker)))
        return 4

    tokens, selected, boundary = planned_prefix([10, 11, 12, 13, 14], [52, 53, 54, 55], [0, 2, 3], [13, 14], upstream)
    assert calls == [([10, 11, 12, 13, 14], [13, 14])]
    assert tokens == [10, 11, 12, 13, 14, 52, 53, 54]
    assert selected == [4, 6, 7]
    assert boundary == 4
    with pytest.raises(ValueError, match='boundary'):
        planned_prefix([2, 3], [6], [1], [4], lambda *_: -1)


def test_support_fit_and_calibration_exact_prefixes_are_disjoint():
    rows = []
    for q in range(4):
        for draw in range(8):
            rows.append({'q': q, 'member': draw, 'token_ids': [1, 2, draw, 4, 5, 6, 7, 8],
                         'outcomes': {'2048': {'pre_boxed_step': 7}}})
    fit, calibration = support_banks(rows, fit_count=16, calibration_count=12)
    sig = lambda bank: {(q, tuple(ids[:p])) for q, ids, offsets in bank for p in offsets}
    assert len(sig(fit)) == 16 and len(sig(calibration)) == 12
    assert not sig(fit) & sig(calibration)
    assert {q for q, _ in sig(fit)} == {0, 1, 2, 3}
    assert all(len(ids) <= 7 for _, ids in sig(fit) | sig(calibration))


def test_control_gate_is_conjunctive_and_checks_pinned_sources():
    source = {'positive_summary_sha256': 's', 'positive_vector_sha256': 'v', 'dev_manifest_sha256': 'd'}
    wins = {'wins': 8, 'losses': 0, 'pair_count': 64, 'one_sided_exact_p': 1 / 256}
    gate = {'status': 'COMPLETE', 'eligible_for_compiler': True, 'source': source,
            'contrasts': {'negative': wins, 'random': wins}}
    assert check_control_gate(gate, source)
    invalid = {**gate, 'contrasts': {'negative': wins, 'random': {**wins, 'one_sided_exact_p': .001}}}
    with pytest.raises(ValueError, match='paired'):
        check_control_gate(invalid, source)
    null = {**gate, 'eligible_for_compiler': False,
            'contrasts': {'negative': wins, 'random': {**wins, 'wins': 1, 'one_sided_exact_p': .5}}}
    assert not check_control_gate(null, source)
    with pytest.raises(ValueError, match='source'):
        check_control_gate(gate, source | {'positive_vector_sha256': 'different'})


def test_sampled_wrapper_overrides_sampler_and_observes_exact_suffix():
    class Output:
        def __getitem__(self,key):
            assert key == (0,slice(3,None))
            return self

        def detach(self): return self
        def cpu(self): return self
        def tolist(self): return [22, 39]

    class Model:
        def generate(self, **kwargs):
            assert kwargs['do_sample'] is True and kwargs['top_k']==0
            assert kwargs['top_p']==.95 and kwargs['temperature']==.6
            assert kwargs['max_new_tokens']==2048
            return Output()

    model = Model()
    before = model.generate
    with sampled_wrapper(model) as suffix:
        model.generate(inputs=np.empty((1,3)),max_new_tokens=2048,top_k=1)
        assert suffix == [[22,39]]
    assert model.generate == before


def test_two_ballots_prefer_frozen_first_occurrence_on_ties():
    correct = {'normalized_key':'60','normalized_correct':True,'strict_answer':'60','strict_correct':True}
    wrong = {'normalized_key':'6','normalized_correct':False,'strict_answer':'6','strict_correct':False}
    assert plurality([[correct,wrong],[wrong,correct]]) == {'normalized':[True,False],'strict':[True,False]}
