import numpy as np

from math_output_controls import reasoning_candidates, select_prefixes, generate_second_batch


def test_direction_from_resolved_same_question_pairs_only():
    rows = []
    feature = np.array([[1., 0.], [-1., 0.], [1000., 0.], [-5., 0.], [6., 0.]])
    for q, correct, kind in [(0,True,'value'), (0,False,'value'), (0,False,'lexical_fallback'),
                             (1,False,'value'), (1,True,'value')]:
        rows.append({'q': q, 'outcomes': {'2048': {'normalized_correct':correct, 'normalized_kind':kind,
                                                    'gold_kind':'value'}}})
    candidates, info = reasoning_candidates(rows, {14:feature}, scale=.03, seed=9)
    v = candidates['l14_positive'][14]
    np.testing.assert_allclose(v, -candidates['l14_negative'][14])
    np.testing.assert_allclose(np.linalg.norm(v), np.linalg.norm(candidates['l14_random'][14]))
    assert candidates['zero'] == {} and info['layers']['14']['mixed_questions'] == 2
    assert info['eligible_trajectories'] == 4 and v[0] > 0


def test_prefix_sampling_is_question_balanced_and_before_box():
    rows = [{'q': q, 'member': m, 'token_ids': list(range(16)),
             'outcomes': {'2048': {'pre_boxed_step': p}}} for q,m,p in [(0,0,5),(0,1,7),(1,0,3),(1,1,4)]]
    prefixes=select_prefixes(rows, max_positions=7, seed=8)
    counts = {q:sum(len(positions) for qid, _, positions in prefixes if qid==q) for q in (0,1)}
    assert counts == {0:4,1:3}
    assert all(0 <= min(positions) <= max(positions) <= 7 for _,_,positions in prefixes)


def test_second_batch_counts_truncation_and_skips_exhausted():
    class Stub:
        def generate(self, panel, assignments, *, max_tokens, ticket_caps, **kwargs):
            assert all(cap <= max_tokens for cap in ticket_caps)
            rows = [{'q': q, 'member': m, 'tokens': min(q+2,cap),
                     'finish_reason': 'length' if cap<q+2 else 'stop', 'answer': '3','correct': True}
                    for (m,q),cap in zip(assignments,ticket_caps)]
            return rows, {}

    output=generate_second_batch(Stub(),'dev',[0,1],{},budget=3,cap=2,slots=4,ingress=2)
    assert [r['tokens'] for r in output['questions'][0]] == [2,1]
    assert output['questions'][0][-1]['budget_abstention']
    assert not output['questions'][0][-1]['correct']
    assert output['generated_tokens']==6 and output['offers']==4


def test_dev_audit_does_not_overwrite_calibration_prefix_matrices(tmp_path):
    from math_output_controls import capture_prefix_matrices

    class Runtime:
        def matched_prefixes(self,panel,inputs,**_):
            rows=[(q,p) for q,_,positions in inputs for p in positions]
            return {'qids':np.array([q for q,_ in rows]),'positions':np.array([p for _,p in rows]),
                    'hidden':np.array([[q,p] for q,p in rows],dtype=float),
                    'base_logits':np.ones((len(rows),2)),'centered_delta':np.zeros((len(rows),2))}
    runner=Runtime()
    calibration=capture_prefix_matrices(runner,'dev',[(1,[2,3],[1])],{},tmp_path)
    audit=capture_prefix_matrices(runner,'dev',[(50,[2,3],[2])],{},tmp_path,storage_name='audit')
    assert calibration['qids'].tolist()==[1]
    assert audit['qids'].tolist()==[50]


def test_audit_same_questions_requires_explicit_opt_in_and_distinct_prefixes():
    import pytest
    from math_output_controls import check_prefix_split
    training=[(0,[1,2,3],[1])]
    with pytest.raises(ValueError,match='share dev questions'):
        check_prefix_split(training,[(0,[1,2,3],[2])])
    assert check_prefix_split(training,[(0,[1,2,3],[2])],allow_same_questions=True)=='same_questions_disjoint_exact_prefixes'
    with pytest.raises(ValueError,match='share an exact dev prefix'):
        check_prefix_split(training,[(0,[1,4,5],[1])],allow_same_questions=True)
