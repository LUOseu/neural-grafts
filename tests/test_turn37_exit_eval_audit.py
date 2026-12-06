import pytest

from turn37_exit_eval_audit import compare_modes, metrics, question_votes


def ticket(slot, tokens, answer, corr, *, strict=None, strict_corr=None, reason='stop'):
    return {'q':0,'slot':slot,'seed':991823+slot, 'text':answer,
            'answer':answer,'correct':corr,'strict_answer':strict if strict is not None else answer,
            'strict_correct':strict_corr if strict_corr is not None else corr,
            'token_ids':[42]*tokens,'tokens':tokens,'finish_reason':reason,'source_row_id':'test-q'}


def test_audit_keeps_strict_and_normalized_results_separate():
    rows = [ticket(0,16,'wrong',False,strict=''),ticket(1,20,'right',True),
            ticket(2,25,'wrong',False,strict='wrong')]
    result = question_votes(rows,2048)
    assert result['normalized']['winner']=='wrong'
    assert result['strict']['winner']=='right'
    assert result['normalized']['covered'] and result['strict']['covered']
    assert result['strict_format_tickets']==2 and result['normalized_format_tickets']==3


def test_censoring_distinguishes_correct_full_cap_and_completed_by_budget():
    good_at_cap=ticket(0,2048,'right',True,reason='length')
    wrong_early=ticket(1,22,'wrong',False)
    result=question_votes([good_at_cap,wrong_early],2048)
    assert result['normalized']['correct']  # tie chronology matches original full bank
    assert result['normalized']['covered']
    assert result['natural_correct_by_budget']['2048'] is False
    assert result['budget_endpoints']['2048']['natural_completed_plurality']['normalized']['winner']=='wrong'
    assert result['at_cap_tickets']==result['length_cutoff_tickets']==1
    assert result['normalized_correct_length_cutoff_tickets']==1


def test_coverage_by_deadline_and_completed_plurality_are_not_same_endpoint():
    rows = [ticket(0,99,'wrong',False),ticket(1,140,'right',True),ticket(2,200,'another',False)]
    out=question_votes(rows,2048,cutoffs=(100,160,2048))
    assert out['natural_correct_by_budget']=={'100':False,'160':True,'2048':True}
    assert out['budget_endpoints']['160']['natural_completed_plurality']['normalized']['correct'] is False
    panel=metrics([out]); assert panel['normalized_accuracy_pct']==0 and panel['normalized_coverage_pct']==100
    assert panel['generation_tokens']==439


def test_strict_correctness_requires_a_vote_key():
    with pytest.raises(ValueError,match='nonempty'):
        question_votes([ticket(0,10,'right',True,strict='',strict_corr=True)],2048)


def test_aggregate_tie_does_not_imply_per_question_identity():
    left=[question_votes([ticket(0,81,'good',True)],2048),question_votes([ticket(0,30,'false',False)],2048)]
    right=[question_votes([ticket(0,123,'false',False)],2048),question_votes([ticket(0,40,'good',True)],2048)]
    row=compare_modes(left,right,['qa','qb'])
    assert row['normalized_accuracy']['accuracy_delta_pp']==0
    assert row['normalized_accuracy']['rescued_ids']==['qa'] and row['normalized_accuracy']['lost_ids']==['qb']
    assert row['both_normalized_correct_efficiency']['questions']==0
    with pytest.raises(ValueError,match='same'):
        compare_modes(left,right,['qa'])


def test_hf_arm_inventory_has_a_replayed_k1_without_independent_cost(tmp_path):
    from formal_discovery import atomic_json,digest
    from turn37_exit_eval_audit import DECODE_SEED, DEV_SHA, GPU_UUID, read_arm
    root=tmp_path/'arms/exit_rft'
    contract={'dev_sha256':DEV_SHA,'locked_loaded':False,'arm':'exit_rft','seed':DECODE_SEED,
              'k_modes':['greedy_k1','sample_k4'],'grade_excluded_from_service_wall':True}
    atomic_json(root/'contract.json',contract)
    k4=[ticket(slot,20+slot,'right',True)|{'seed':DECODE_SEED+slot*4096} for slot in range(4)]
    pending={}
    for name,rows,replayed in [('greedy_k1',k4[:1],False),('sample_k4',k4,False),('sample_k1',k4[:1],True)]:
        path=root/f'{name}.json'; rec={'arm':'exit_rft','mode':name,'question_count':1,'rows':rows,
            'generated_tokens':sum(t['tokens'] for t in rows),'replay':replayed,
            'service_wall_s':None if replayed else 1.,'generation_wall_s':None if replayed else .8,
            'grading_wall_s':None if replayed else .2}
        if replayed:
            rec.update(source_mode='sample_k4',source_sha256=pending['sample_k4'])
        atomic_json(path,rec); pending[name]=digest(path)
    summary={'status':'COMPLETE','arm':'exit_rft','contract_sha256':digest(root/'contract.json'),
             'device':{'gpu_uuid':GPU_UUID,'max_tokens':2048,'temperature':.6,'top_p':.95},
             'receipt_sha256':pending,'setup_s':1.0}
    atomic_json(root/'summary.json',summary)
    arm=read_arm(tmp_path,'exit_rft',['test-q'])
    assert arm['modes']['sample_k1']['logistics']['native_batch_gpu_h'] is None
    assert arm['modes']['sample_k4']['logistics']['native_batch_gpu_h']==pytest.approx(1./3600)
    assert arm['modes']['sample_k1']['totals']['normalized_correct_questions']==1
    bad = k4[0]|{'token_ids':[1]*20}
    atomic_json(root/'sample_k1.json',rec|{'rows':[bad]})
    summary['receipt_sha256']['sample_k1']=digest(root/'sample_k1.json'); atomic_json(root/'summary.json',summary)
    with pytest.raises(ValueError,match='larger-bank replay'):
        read_arm(tmp_path,'exit_rft',['test-q'])
