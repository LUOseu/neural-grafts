import pytest

from turn42_training_audit import epoch_rewards


def test_epoch_rewards_pairs_question_id_across_visitation_orders():
    rows = [
        {'questions':['a','b'],'rewards':[0]*8+[1]*8},
        {'questions':['b','a'],'rewards':[1]*8+[1]*8},
    ]
    data = epoch_rewards(rows,['a','b'],2)
    assert data['epochs'][0]['reward_rate'] == .5
    assert data['epochs'][1]['reward_rate'] == 1.
    assert data['paired_epoch2_minus_epoch1']['mean_delta_pp'] == 50.


def test_partial_epoch_is_not_given_a_full_epoch_score():
    rows = [{'questions':['b'],'rewards':[1]*8}]
    assert epoch_rewards(rows,['a','b'],1) == {'epochs':[],'paired_epoch2_minus_epoch1':None}


def test_duplicate_question_cannot_count_as_complete_epoch():
    rows = [{'questions':['a','a'],'rewards':[0]*16}]
    with pytest.raises(ValueError,match='support coverage'):
        epoch_rewards(rows,['a','b'],2)
