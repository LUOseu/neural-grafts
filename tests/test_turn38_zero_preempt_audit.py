from turn38_zero_preempt_audit import same_slots


def test_same_slots_compares_only_q_clustered_shared_slots():
    a = [{'q':1,'slot':0,'seed':7,'correct':False,'token_ids':[1],'answer':'a'}]
    b = [{'q':1,'slot':0,'seed':7,'correct':True,'token_ids':[2],'answer':'b'},
         {'q':1,'slot':8,'seed':9,'correct':False,'token_ids':[3],'answer':'c'}]
    x = same_slots(a,b)
    assert x['common_slots']==1 and x['paired_token_mismatches']==1
    assert x['paired_correctness_pp']==100 and x['paired_question_bootstrap_95_pp']==[100,100]
