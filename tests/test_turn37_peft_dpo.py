from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from turn37_peft_dpo import completion_region, summarize_validation, validation_key


def test_completion_region_only_scores_completion_tokens():
    assert completion_region([11,12,13],[5,6,7])==([11,12,13,5,6], [5,6,7],2)
    assert completion_region([11],[5])==([11],[5],0)
    with pytest.raises(ValueError,match='nonempty'):
        completion_region([1],[])


def test_dpo_calibration_is_question_equal_and_initial_ties_count_half():
    # Two pairs with one query must not get twice the mass of another query.
    zero = summarize_validation([('a',0.),('a',0.),('b',0.)],beta=.1)
    assert zero['question_equal_pair_win_rate']==.5
    assert zero['questions']==2 and zero['pairs']==3
    assert zero['question_equal_dpo_loss']==pytest.approx(.6931471805599453)
    mixed = summarize_validation([('a',20.),('a',20.),('b',-20.)],beta=.1)
    assert mixed['question_equal_pair_win_rate']==.5
    bad = summarize_validation([('a',-20.),('b',-20.)],beta=.1)
    assert validation_key(mixed|{'lr':.0001,'epoch':3}) < validation_key(bad|{'lr':.0001,'epoch':3})


def test_calibration_tie_prefers_less_training_then_smaller_lr():
    metric = {'question_equal_dpo_loss':.5}
    assert validation_key(metric|{'lr':.001,'epoch':1}) < validation_key(metric|{'lr':.0001,'epoch':2})
    assert validation_key(metric|{'lr':.0001,'epoch':1}) < validation_key(metric|{'lr':.001,'epoch':1})
