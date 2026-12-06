from pathlib import Path

import pytest

from turn36_probability_fork_audit import analyze, audit_anchor, compare, evaluate, plurality


def ticket(q, slot, answer, right, certainty=None, *, parent=None, fork=None):
    out = {'q': q, 'slot': slot, 'answer': answer, 'correct': right,
           'strict_answer': answer, 'strict_correct': right, 'token_ids': [int(slot)],
           'seed': q + 1000*slot, 'tokens': 1, 'pre_boxed_self_certainty': certainty,
           'fork_at': fork, 'parent_slot': parent, 'inherited_token_ids': []}
    if parent is not None:
        out['inherited_token_ids'] = [88]
    return out


def simple(answers):
    return [ticket(0,i,key, key == 'right', score) for i,(key,score) in enumerate(answers)]


def test_frozen_certainty_selector_only_breaks_plurality_ties():
    tied = simple([('wrong', 2.),('right', 3.),('wrong', 1.),('right', None),('third', 99.)])
    assert plurality(tied)['winner'] == 'wrong'
    assert plurality(tied)['certainty_winner'] == 'right'
    assert plurality(tied)['co_leaders'] == ['wrong', 'right']
    assert plurality(tied + [ticket(0,5,'wrong',False,0.)])['certainty_winner'] == 'wrong'
    no_data = simple([('wrong',None),('right',None)])
    assert plurality(no_data)['certainty_winner'] == 'wrong'  # chronological
    equal = simple([('wrong',3.),('right',3.)])
    assert plurality(equal)['certainty_winner'] == 'wrong'


def test_outcome_distinguishes_a_novel_winner_from_a_new_candidate():
    head = simple([('wrong',1.),('wrong',1.),('a',1.),('b',1.)])
    tail = [ticket(0,4,'right',True,1.)]
    out = evaluate(head, tail)
    assert out['novel_candidate'] and not out['novel_winner']
    full = evaluate(head, tail+[ticket(0,5,'right',True) for i in range(2)])
    assert full['novel_candidate'] and full['novel_winner']
    first_covered = evaluate(head[:3]+[ticket(0,3,'right',True)], tail+[ticket(0,5,'right',True)])
    assert first_covered['correct'] and not first_covered['novel_candidate'] and not first_covered['novel_winner']


def test_equal_correct_totals_can_hide_disagreement():
    left = [dict(winner='a', correct=True, covered=True), dict(winner='x', correct=False, covered=False)]
    right = [dict(winner='z', correct=False, covered=True), dict(winner='y', correct=True, covered=True)]
    result = compare(left, right, ['q1','q2'])
    assert result['winner_correctness']['accuracy_delta_pp'] == 0
    assert result['winner_correctness']['rescued_ids'] == ['q1']
    assert result['winner_correctness']['lost_ids'] == ['q2']
    assert result['answer_exact_match_questions'] == 0
    assert result['coverage']['lost_ids'] == ['q2']


def test_dev_anchors_have_local_index_not_global_index():
    rows = [{'source_row_id': f's{i}'} for i in range(120)] + [{'source_row_id': f'd{i}'} for i in range(64)]
    rows[132]['source_row_id'] = 'prealgebra/train:1141'
    rows[138]['source_row_id'] = 'number_theory/train:343'
    assert audit_anchor(rows, 12) == (132, 'prealgebra/train:1141')
    assert audit_anchor(rows, 18) == (138, 'number_theory/train:343')
    with pytest.raises(ValueError, match='anchor'):
        audit_anchor(rows[:132] + [{'source_row_id':'q12 wrong identity'}] + rows[133:],12)


def test_independent_fork_audit_reconstructs_probability_and_certainty():
    from turn36_probability_fork_audit import validate_ticket
    step = 24
    parent = ticket(0,0,'right',True)
    parent.update({'token_ids':[7] * 100,'tokens':100,'prompt_token_ids':[99], 'pre_boxed_step':80,
                   'raw_top_token_ids':[[7,2,3,4]]*100,
                   'raw_top_logprobs_fp32':[[-.2,-2.0,-4.,-5.]]*100,'certainty_trace_fp32':[2.]*100})
    child = ticket(0,4,'right',True,2.25,parent=0,fork=step)
    carried = parent['token_ids'][:step]+[2]
    child.update({'inherited_token_ids':carried,'prompt_token_ids':[99]+carried, 'forced_raw_logprob':-2.,
                  'token_ids':[5]*10,'tokens':10,'certainty_trace_fp32':[4.]*10,
                  'pre_boxed_step_combined':28,'pre_boxed_self_certainty':(25*2+3*4)/28})
    validate_ticket(child,{0:parent})
    with pytest.raises(ValueError,match='probability floor'):
        validate_ticket(child|{'forced_raw_logprob':-4.},{0:parent})
    with pytest.raises(ValueError,match='Combined pre-box'):
        validate_ticket(child|{'pre_boxed_self_certainty':1.},{0:parent})


def test_exact_parent_slot_matching_tracks_fresh_fallback():
    from turn36_probability_fork_audit import ENTROPY, route
    head = [ticket(0,i,f'q{i}',False) for i in range(4)]
    tail = [ticket(0,i,'a',False)|{'planned_parent_slot':(i-4)//3} for i in range(4,16)]
    tail[0] |= {'parent_slot':0,'fork_at':24,'inherited_token_ids':[4],'eligible_positions':1,
               'eligible_alternatives':1,'forced_raw_logprob':-2.,'prompt_token_ids':[7,8,4]}
    report = route(head,tail,ENTROPY)
    assert report['real_fork_slots']==[4] and report['fallback_slots']==list(range(5,16))
    assert report['legal_positions_and_alternatives_by_active_parent']=={'0':[1,1]}
    with pytest.raises(ValueError,match='allocation'):
        route(head,tail[:-1]+[tail[-1]|{'planned_parent_slot':0}],ENTROPY)


def test_full_analysis_recomputes_epoch_with_same_card_partition_costs(tmp_path, monkeypatch):
    import turn36_probability_fork_audit as run
    from formal_discovery import atomic_json, digest

    support = [{'source_row_id': f's{i}'} for i in range(120)]
    dev = [{'source_row_id': run.DEV_ANCHORS.get(i,f'd{i}')} for i in range(64)]
    ids = [q['source_row_id'] for q in support+dev]
    monkeypatch.setattr(run,'read_panel',lambda path,panel: support if panel=='support' else dev)
    monkeypatch.setattr(run,'read_prior',lambda prior,ids: {'summary_sha256':'prior', 'protocol_sha256':'priorprotocol',
                                                           'arms':{},'agreement_gate_vs_native':{}})
    protocol = {'panel_sha256':run.PANEL_SHAS,'panel_sizes':run.PANEL_SIZES,'question_ids':ids,
                'locked_loaded':False,'time_scope':'pooled','runner_sha256':'r'} | run.FORK_PROTOCOL
    atomic_json(tmp_path/'protocol.json',protocol)
    atomic_json(tmp_path/'smoke.json',{})
    stamps = {}
    for arm in run.ARMS:
        head = [[ticket(q,k,'right',True,2.)|{'seed':run.request_seed(q,k,protocol['seed'])}
                 for k in range(12 if arm==run.NATIVE else 4)] for q in range(184)]
        tail = [[] for q in head]
        outcomes = [run.evaluate(h,[])|{'source_row_id':qid} for h,qid in zip(head,ids)]
        receipt = tmp_path/'arms'/f'{arm}.json'
        atomic_json(receipt,{'arm':arm,'first':head,'second':tail,'outcomes':outcomes,'first_phase':{},
                             'second_phase':None,'wall_s':360.,'first_wave_parity':None})
        stamps[arm]={'receipt_sha256':digest(receipt),'generated_tokens':sum(map(len,head)),
                     'real_forks':0,'wall_s':360.,'gpu_h':.1}
    atomic_json(tmp_path/'summary.json',{'status':'COMPLETE','arms':stamps,'protocol_sha256':digest(tmp_path/'protocol.json'),
                'smoke_sha256':digest(tmp_path/'smoke.json'),'device':{},'model_load_s':10.,'warmup_s':1.})
    out = analyze(tmp_path,Path('unused_support'),Path('unused_dev'),Path('unused_prior'),{})
    assert out['panels']['pooled']['arms'][run.NATIVE]['pooled_gpu_cost']['gpu_h']==.1
    assert out['panels']['dev']['arms'][run.NATIVE]['pooled_gpu_cost'] is None
    assert out['panels']['dev']['agreement_gate_vs_native']['comparisons']['answer_exact_match_questions']==64
    assert out['dev_anchors']['12']['global_q']==132
    assert 'Entropy vs random' in run.render(out)
    path = tmp_path/'stable.json'
    run.stable_write(path,out)
    run.stable_write(path,out)


def test_balanced_same_bank_cut_keeps_two_slots_per_parent():
    from turn36_probability_fork_audit import cut_suffix
    rows = [{'slot':s} for s in range(4,16)]
    assert [q['slot'] for q in cut_suffix(rows,False)] == list(range(4,12))
    assert [q['slot'] for q in cut_suffix(rows,True)] == [4,5,7,8,10,11,13,14]
    assert cut_suffix([],True) == []


def test_physical_duplicate_prompts_are_counted_across_parent_slots():
    from turn36_probability_fork_audit import ENTROPY, route
    head = [ticket(0,i,f'q{i}',False) for i in range(4)]
    tail = [ticket(0,i,'a',False)|{'planned_parent_slot':(i-4)//3} for i in range(4,16)]
    for index in (0,3):
        tail[index] |= {'parent_slot':index//3,'fork_at':24,'inherited_token_ids':[4],
                        'prompt_token_ids':[7,8,4], 'eligible_positions':1,
                        'eligible_alternatives':1,'forced_raw_logprob':-2.}
    got=route(head,tail,ENTROPY)
    assert got['real_forks']==2 and got['unique_physical_fork_prompts']==1
    assert got['duplicated_fork_request_count']==1
    assert got['duplicate_prompt_groups']==[{'slots':[4,7],'parent_slots':[0,1], 'seeds':[4000,7000]}]


def test_exact_legal_set_and_seeded_replay_actions_include_fallbacks():
    from turn36_probability_fork_audit import ENTROPY, RANDOM, legal_positions, replay_parent
    raw = {'slot':2,'token_ids':[7]*96,'pre_boxed_step':64,'entropy_trace_fp32':[0.]*96,
           'raw_top_token_ids':[[7,9,10,101] for i in range(96)],
           'raw_top_logprobs_fp32':[[-.1,-4.,-5.,-5.] for i in range(96)]}
    raw['raw_top_logprobs_fp32'][16]=[-.1,-2.8,-4.,-.12]
    raw['raw_top_logprobs_fp32'][22]=[-.1,-4.,-2.9,-.12]
    raw['raw_top_logprobs_fp32'][40]=[-.1,-2.8,-2.9,-.12]  # beyond half prebox
    raw['entropy_trace_fp32'][22]=2.0
    tokenizer={'vocab_size':100,'special_token_ids':[99,101]}
    options=legal_positions(raw,tokenizer)
    assert options=={16:[(9,-2.8)],22:[(10,-2.9)]}
    e=replay_parent(132,raw,ENTROPY,tokenizer,360326)
    r=replay_parent(132,raw,RANDOM,tokenizer,360326)
    assert e['eligibility_sha256']==r['eligibility_sha256']
    assert e['coordinates']==[(22,10,-2.9),(16,9,-2.8),None]
    assert r['coordinates']==replay_parent(132,raw,RANDOM,tokenizer,360326)['coordinates']
    assert r['coordinates'][2] is None


def test_recovered_cost_is_measured_cold_suffix_plus_original_head():
    from turn36_probability_fork_audit import BASE, recovery_cost
    protocol={'original_head_wall_s':5.}
    arm={'standalone_suffix_wall_s':12.,'original_head_wall_s':5.,'wall_s':17.}
    measured=recovery_cost(BASE,dict(arm),dict(arm),protocol)
    assert measured['standalone_suffix_wall_s']==12.
    assert measured['original_head_wall_s']==5.
    assert measured['actual_contiguous_end_to_end_gpu_h'] is None
    with pytest.raises(ValueError,match='sum'):
        recovery_cost(BASE,arm|{'wall_s':16.},dict(arm),protocol)


def test_recovery_checks_frozen_origin_canonical_head_and_exact_abort(tmp_path, monkeypatch):
    import turn36_probability_fork_audit as run
    from formal_discovery import atomic_json, digest
    original=tmp_path/'original'/'race'; ids=['q']
    atomic_json(original/'protocol.json',{'question_ids':ids,'locked_loaded':False,'panel_sha256':run.PANEL_SHAS})
    atomic_json(original/'partial.json',{'arms':{run.NATIVE:{},run.BASE:{}}})
    (original.parent/'worker.log').write_text("ValueError: Gated arms do not share the exact same first wave: "
        "{'tokens': 392, 'answers': 242, 'total': 736}\n")
    t=ticket(0,0,'right',True,1.)
    row=run.evaluate([t],[])|{'source_row_id':'q','generated_tokens':1}
    before={run.NATIVE:{'receipt_sha256':'native','questions':[row]},
            run.BASE:{'receipt_sha256':'live','questions':[row],'first_bank_canonical_sha256':'head',
                      'suffix_coordinates':[[]],
                      'cost':{'wall_s':25.,'first_phase':{'generation_s':5.,'readout_s':2.}}}}
    monkeypatch.setattr(run,'read_arm',lambda _,summary,name,ids,tokenizer,protocol:before[name])
    recovery={'source_protocol_sha256':digest(original/'protocol.json'),
              'source_partial_sha256':digest(original/'partial.json'),'source_native_receipt_sha256':'native',
              'source_live_resample_receipt_sha256':'live','source_live_resample_wall_s':25.,
              'original_head_wall_s':7.,'failed_first_wave_parity':run.FAILED_PARITY}
    replay={name:before[run.BASE] if name!=run.NATIVE else before[run.NATIVE] for name in run.ARMS}
    got=run.verify_recovery(original,replay,ids,{},recovery)
    assert got['canonical_first_bank_sha256']=='head' and got['no_failed_arm_quality_claim']
    replay[run.ENTROPY]=replay[run.ENTROPY]|{'first_bank_canonical_sha256':'corrupt'}
    with pytest.raises(ValueError,match='canonical first bank'):
        run.verify_recovery(original,replay,ids,{},recovery)
