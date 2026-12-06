from level5_gated_fork_turn35 import fork_jobs, select_fork, solve_variant, make_offers


def ticket(slot=0, seen=7, top=(7, 9, 11, 13)):
    size = 100
    return {'slot':slot,'token_ids':[seen]*size,'pre_boxed_step':80,
            'entropy_trace_fp32':[.0]*28+[4.]+[.0]*(size-29),
            'raw_top_token_ids':[list(top)]*size,'answer':'1'}


def test_fork_excludes_sample_special_and_late_positions():
    row = ticket()
    row['entropy_trace_fp32'][50] = 20
    row['entropy_trace_fp32'][5] = 100
    point, alts = select_fork(row, {9}, 100)
    assert point == 28
    assert alts == [11, 13]


def test_fork_jobs_reuse_exact_prefix_and_charge_it_against_cap():
    parents = [ticket(slot=i, seen=i+5) for i in range(4)]
    jobs = fork_jobs(3, [101, 102], parents, {9}, 100)
    assert len(jobs) == 8
    assert len({j['slot'] for j in jobs}) == 8
    assert all(j['prompt_ids'] == [101, 102]+j['inherited'] for j in jobs)
    assert all(j['inherited'][-1] != parents[j['parent_slot']]['token_ids'][j['fork_at']] for j in jobs)
    assert all(j['max_tokens']+len(j['inherited']) == 2048 for j in jobs)
    assert len({tuple(j['prompt_ids']) for j in jobs}) == 8


def test_fork_without_valid_entropy_can_fall_back_to_fresh_request():
    parents = [ticket(slot=i) for i in range(4)]
    for row in parents:
        row['pre_boxed_step'] = 30
    jobs = fork_jobs(5, [101], parents, {9}, 100)
    assert len(jobs) == 8 and all(j['prompt_ids']==[101] for j in jobs)
    assert all(j['inherited']==[] and j['fork_at'] is None for j in jobs)
    assert len(make_offers({0:[101],3:[102]}, range(12))) == 24


def test_four_different_prompts_preserve_question_and_avoid_answer_leak():
    frozen = [{'role':'system','content':'Solve.'},{'role':'user','content':r'A problem. Put result in \boxed{...}.'}]
    variants = [solve_variant(frozen,i) for i in range(4)]
    assert len({v[-1]['content'] for v in variants}) == 4
    assert all(r'\boxed{...}' in v[-1]['content'] for v in variants)
    assert all(v[0] == frozen[0] for v in variants)
    assert frozen[-1]['content'] == r'A problem. Put result in \boxed{...}.'


def test_verifier_checks_prompt_ancestry_and_suffix_lengths():
    import pytest
    from audit_level5_gated_fork_turn35 import check_ticket
    parent = {'slot':0,'prompt_token_ids':[1],'token_ids':[2,3,4]}
    row = {'slot':4,'prompt_token_ids':[1,2,9],'token_ids':[5,6],'inherited_token_ids':[2,9],
           'fork_at':1,'parent_slot':0,'entropy_trace_fp32':[1,1],'certainty_trace_fp32':[1,1],
           'chosen_raw_logprob_trace_fp32':[-1,-1],'raw_top_token_ids':[[],[]]}
    check_ticket(row,{0:parent})
    with pytest.raises(ValueError,match='ancestry'):
        check_ticket(row|{'prompt_token_ids':[7,2,9]},{0:parent})
    with pytest.raises(ValueError,match='aligned'):
        check_ticket(row|{'entropy_trace_fp32':[1]},{0:parent})
