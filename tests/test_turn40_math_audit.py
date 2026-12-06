from turn40_math_audit import schedule_indices


def test_two_frozen_passes_have_every_question_once_per_epoch():
    x=schedule_indices(120,30,8,40126)
    assert len(x)==30 and all(len(set(r))==8 for r in x)
    assert sorted(sum(x[:15],[]))==list(range(120))
    assert sorted(sum(x[15:],[]))==list(range(120))
    assert x==schedule_indices(120,30,8,40126)
