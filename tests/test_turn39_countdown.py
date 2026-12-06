import pytest

from turn39_countdown import split_paired_questions, choose_scale


def test_splits_by_puzzle_not_pair_and_is_order_independent():
    rows=[{'q':i,'puzzle':{'source_row_id':50+i},'pairs':[(0,1),(2,3)]} for i in range(38)]
    fit,cal=split_paired_questions(rows)
    assert len(fit)==28 and len(cal)==10
    assert set(q['q'] for q in fit).isdisjoint(q['q'] for q in cal)
    assert [q['q'] for q in split_paired_questions(rows[::-1])[1]]==[q['q'] for q in cal]
    with pytest.raises(ValueError,match='unique'):
        split_paired_questions(rows[:-1]+rows[:1])


def test_kl_selection_hard_filters_target_window():
    a={.25:.005, .5:.010, .75:.012,1.:.016}
    assert choose_scale(a)==.75
    assert choose_scale({1.:.1,.5:.005}) is None


def test_preanswer_score_uses_committed_prefix_before_last_complete_tag():
    from turn39_countdown_eval import answer_onset
    class Chars:
        def decode(self,ids,skip_special_tokens=True):return ''.join(map(chr,ids))
    msg='working <answer>bad</answer> revise <answer>1</answer>'
    assert answer_onset(Chars(),list(map(ord,msg)),msg)==msg.rfind('<answer>')
    assert answer_onset(Chars(),list(map(ord,'working')), 'working') is None


def test_certainty_resolves_tie_and_reorders_verify_first_without_truth():
    from turn39_countdown_eval import certainty_comparison
    rows=[dict(slot=0,answer='70',correct=False,official_correct=False,tokens=20,preanswer_certainty=8.),
          dict(slot=1,answer='65',correct=True,official_correct=True,tokens=40,preanswer_certainty=10.)]
    got=certainty_comparison(rows)
    assert got['certainty_tie_author_verified'] and got['certainty_tie_answer']=='65'
    assert got['ranked_verify_first_calls']==1 and got['ranked_verify_first_tokens']==40


def test_exact_calibration_band_and_disjointness_are_hard_audit_gates():
    from audit_turn39_countdown import validate_calibration
    plan=[{'q':i,'slot':0,'positions':list(range(16))} for i in range(10)]
    train={'calibration_plan':plan,'test_used':False,'arms':{a:{'exported_per_question_kl':[.011]*10}
        for a in ('exit32','last2','full')},'calibration_questions':10,'train_questions':28,'train_pairs':37,
        'calibration_pairs_not_trained':13,'calibration_positions':160}
    bank={'train_questions':[{'q':i} for i in range(10,38)],'calibration_questions':[{'q':i} for i in range(10)],
          'calibration_plan':plan}
    merged={'status':'PASS','per_question_kl':[.011]*10,'mean_kl':.011,'calibration_plan':plan}
    got=validate_calibration(train,bank,merged)
    assert got['last2']['mean']==pytest.approx(.011)
    with pytest.raises(ValueError,match='overlap'):
        validate_calibration(train,bank|{'train_questions':[{'q':i} for i in range(9,37)]},merged)
    with pytest.raises(ValueError,match='merged'):
        validate_calibration(train,bank,merged|{'mean_kl':.04})
