from decimal import Decimal

from gsm8k_format_audit import canonical, matched_delta, numeric_answer, within_question_auc


def test_numeric_vote_keys_merge_true_format_variants_excluding_malformed_strings():
    assert [canonical(numeric_answer(s)) for s in ('6,250.', '6250', '6250.00')] == ['6250'] * 3
    assert canonical(numeric_answer('-0.000')) == '0'
    assert canonical(numeric_answer('0.1234567890123456789012345678901234567890')) == '0.123456789012345678901234567890123456789'
    assert [numeric_answer(s) for s in ('1,23', '.', 'None', '2.3.4', '3e3')] == [None] * 5
    assert numeric_answer('-.125') == Decimal('-0.125')


def test_math_auc_requires_valid_numeric_positive_and_negative_in_same_question():
    import numpy as np

    panel = {'math': np.array([[True, True, True], [False,False,False]]),
             'numeric': np.array([['1','1','2'],['0','','3']])}
    a = within_question_auc([3,3,1,1,2,4], panel, numeric_only=True)
    b = within_question_auc([3,3,2,3,2,2], panel, numeric_only=True)
    assert a['by_qid'] == {0: 1.0, 2: 0.0}
    assert a['macro_auc'] == .5
    assert matched_delta(a,b)['delta_auc'] == 0.
