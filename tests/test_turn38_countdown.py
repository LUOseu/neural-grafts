import json

import pytest

from turn38_countdown import choose_pairs, score_bank, support_dev_projection


def test_projection_never_parses_test_value(tmp_path):
    path=tmp_path/'split.json'
    path.write_text('{\n  "support": [{"source_row_id": 1}],\n  "dev": [{"source_row_id": 2}],\n'
                    '  "test": SHOULD NEVER BE PARSED\n')
    assert support_dev_projection(path)=={'support':[{'source_row_id':1}],'dev':[{'source_row_id':2}]}


def test_pairs_same_question_valid_natural_and_distinct_length_nearest():
    def r(slot,length,correct,answer='1',reason='stop'):
        return {'member':slot,'tokens':length,'correct':correct,'answer':answer,'finish_reason':reason}
    data=[r(0,11,True),r(1,30,True),r(2,13,False),r(3,29,False),r(4,30,False,'', 'stop'),r(5,11,False,'1','length')]
    assert choose_pairs(data)==[[1,3],[0,2]]


def test_countdown_all_votes_and_public_verifier_differ():
    ballots=[{'answer':'70','correct':False,'official_correct':False,'tokens':50},
             {'answer':'65','correct':True,'official_correct':True,'tokens':80},
             {'answer':'70','correct':False,'official_correct':False,'tokens':70}]
    out=score_bank(ballots)
    assert out['winner']=='70' and out['winner_correct'] is False
    assert out['coverage'] is True and out['official_verified_coverage'] is True
    assert out['official_verify_first_calls']==2 and out['official_verify_first_tokens']==130
    bad=[{'answer':'','correct':False,'official_correct':False,'tokens':10}]
    assert score_bank(bad)['winner']=='' and score_bank(bad)['official_verify_first_calls']==1
