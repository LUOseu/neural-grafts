import numpy as np
import pytest

from math_pilot_audit import leave_question_out, paired_question_audits, plurality_metrics


def test_loo_never_fits_on_held_question_and_auc_counts_ties():
    questions = np.repeat([3, 7, 9], 3)
    flags = np.tile([True, False, False], 3)
    x = np.tile([[1., 0.], [0., 0.], [1., 0.]], (3, 1))
    seen = []

    class Probe:
        def predict(self, values):
            return values[:, 0]

    def spy(data, correct, train_questions, **kwargs):
        seen.append(set(train_questions))
        return Probe()

    result = leave_question_out(x, questions, flags, np.ones(len(x), bool), fit=spy)
    assert seen == [{7, 9}, {3, 9}, {3, 7}]
    assert result['by_question'] == {'3': .75, '7': .75, '9': .75}


def test_pair_bootstrap_requires_same_question_population():
    left, right = {'by_question': {'2': 1., '4': 0.}}, {'by_question': {'2': .5, '4': .5}}
    delta = paired_question_audits(left, right)
    assert delta['delta_auc'] == 0.
    assert delta['question_bootstrap_95'] == [-.5, .5]
    with pytest.raises(ValueError, match='same question'):
        paired_question_audits(left, {'by_question': {'2': 1.}})


def test_abstentions_do_not_outvote_and_ties_choose_first_complete_answer():
    metric = plurality_metrics({1: [('a',False),('b',True),('', False)], 3: [('b', True),('', False),('',False)]})
    assert metric['aggregation_loss_pp'] == 50.
    assert metric['covered_but_wrong_qids'] == [1]
    assert metric['winner_correct_qids'] == [3]
