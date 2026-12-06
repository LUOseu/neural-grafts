import pytest

from batched_wave_replay import allocation, certificate, observed, simulate


def _r(a='',good=False,tokens=2,c=0.5):
    return {'answer':a,'correct':good,'tokens':tokens,'certainty':c}


def test_offer_allocation_preserves_budget_never_uses_later_votes_or_correct_flags():
    easy=[_r('a',True)]*8
    hard=[_r('b'),_r('c'),_r('a',True),_r('d')]+[_r('a',True)]*4
    picks=allocation([easy,hard],6,8,'agreement_certainty')
    assert picks==[4,8]
    a,b=map(list,(easy,hard))
    a[4:]=[_r('z')]*4
    b[4:]=[_r('z')]*4
    a[:4]=[row|{'correct':False} for row in a[:4]]
    assert allocation([a,b],6,8,'agreement_certainty')==picks


def test_exact_wave_can_certify_k6_but_not_k8_with_four_votes():
    votes=[[_r('a',True)]*4+[_r('z')]*4]
    result=certificate(votes,6)
    assert result['flips']==0 and result['exit_after4']==[0] and result['saved_offers']==2
    assert certificate(votes,8)['exit_after4']==[]


def test_common_budget_charges_partial_ticket_but_it_is_an_abstention():
    votes=[[_r('a',True),_r('a',True)],[_r('z'),_r('a',True)]]
    replay=simulate(votes,[2,2],7)
    assert replay['tokens']==7 and replay['complete_votes']==[2,1]
    assert replay['budget_cut_ticket']=={'q':1,'slot':1,'tokens':1}
    assert replay['wins']==[True,False]


def test_winner_rejects_conflicting_answer_labels():
    with pytest.raises(ValueError,match='inconsistent'):
        simulate([[_r('a'),_r('a',True)]],[2])


def test_chronological_champion_can_stop_at_k8_with_four_unanimous_votes():
    votes=[[_r('a',True)]*4+[_r('z')]*4]
    result=certificate(votes,8,earliest_tie=True)
    assert result['flips']==0 and result['exit_after4']==[0]
    earlier_rival=[[_r('z'),_r('a',True),_r('a',True),_r('a',True),_r('z'),_r('z')]]
    assert certificate(earlier_rival,6,earliest_tie=True)['exit_after4']==[]
