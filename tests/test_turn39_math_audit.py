from turn39_math_audit import cluster_seeds

def test_seed_average_resamples_questions_not_independent_draws():
    d=cluster_seeds([[True,False],[False,True]],[[False,True],[True,False]])
    assert d['questions']==2 and d['seeds']==2
    assert d['mean_delta_pp']==0
    assert d['question_bootstrap_95_pp']==[0,0]
