import pytest


def test_native_gpu_guard_requires_numeric_visibility_and_physical_identity(monkeypatch):
    import sys
    from types import SimpleNamespace

    from turn40_countdown_eval import guard_gpu

    uuid = 'GPU-a535ac68-03b5-16cc-fa14-2f83d50c8a0a'
    physical = SimpleNamespace(uuid=uuid.removeprefix('GPU-'))
    cuda = SimpleNamespace(device_count=lambda: 1, get_device_properties=lambda _: physical)
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(cuda=cuda))
    monkeypatch.setattr('turn40_countdown_eval.subprocess.check_output', lambda *a, **k: f'{uuid}, 1\n')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    guard_gpu(uuid)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', uuid)
    with pytest.raises(ValueError, match='numeric'):
        guard_gpu(uuid)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    physical.uuid = 'another-gpu'
    with pytest.raises(ValueError, match='identity'):
        guard_gpu(uuid)


def test_projection_stops_before_any_other_partition(tmp_path):
    from turn40_countdown_data import support_only
    path = tmp_path / 'archival.json'
    path.write_text('{\n  "support": [\n    {"source_row_id": 1, "numbers": [1, 2], "target": 3}\n'
                    '  ],\n  "dev": [ deliberately not valid JSON')
    assert support_only(path) == [{'source_row_id': 1, 'numbers': [1, 2], 'target': 3}]
    path.write_text('{\n  "dev": [\n')
    with pytest.raises(ValueError, match='first'):
        support_only(path)


def test_official_binary_reward_and_frozen_chat():
    from turn40_countdown_data import make_prompt, reward
    p = {'source_row_id': 9, 'numbers': [1, 2], 'target': 3}
    assert reward('<think>1 plus 2</think>\n<answer>1+2</answer>', p) == 1.
    assert reward('<think>1 plus 2</think>\n<answer>1+1+1</answer>', p) == 0.
    assert reward('<think>1 plus 2</think>\n<answer>3</answer>', p) == 0.
    system, user = make_prompt(p)
    assert system['role'] == 'system' and user['role'] == 'user'
    assert 'Using the numbers [1, 2], create an equation that equals 3.' in user['content']


def test_adapter_contract_requires_all_seven_projections_and_exact_depth():
    from turn40_countdown_eval import TARGET_MODULES, validate_adapter_config
    p = {'peft_type': 'LORA', 'r': 16, 'target_modules': sorted(TARGET_MODULES), 'layers_to_transform': [26, 27]}
    validate_adapter_config(p, 'last2')
    with pytest.raises(ValueError, match='seven'):
        validate_adapter_config(p | {'target_modules': ['q_proj', 'v_proj']}, 'last2')
    with pytest.raises(ValueError, match='depth'):
        validate_adapter_config(p, 'last4')


def test_native_ballot_metrics_distinguish_official_coverage_and_plurality():
    from turn40_countdown_eval import ballot_metrics
    rows = [{'answer': '5', 'correct': False, 'official_correct': False, 'tokens': 30, 'finish_reason': 'stop'},
            {'answer': '5', 'correct': False, 'official_correct': False, 'tokens': 40, 'finish_reason': 'length'},
            {'answer': '7', 'correct': True, 'official_correct': True, 'tokens': 35, 'finish_reason': 'stop'}]
    result = ballot_metrics(rows)
    assert result['official_verified_coverage'] and not result['official_plurality_representative_correct']
    assert result['official_verify_first_calls'] == 3 and result['truncated_tickets'] == 1


def test_same_pass_certainty_reorders_only_after_complete_native_ballot():
    from turn40_countdown_eval import ballot_metrics
    rows = [{'answer':'5','correct':False,'official_correct':False,'tokens':30,'finish_reason':'stop','preanswer_certainty':8.},
            {'answer':'7','correct':True,'official_correct':True,'tokens':22,'finish_reason':'stop','preanswer_certainty':9.}]
    result = ballot_metrics(rows)
    assert result['winner']=='5' and result['certainty_tie_answer']=='7'
    assert result['official_verify_first_tokens']==52 and result['ranked_verify_first_tokens']==22


def test_audit_rejects_nonzero_reward_for_training_cap():
    from audit_turn40_countdown import check_step
    row = {'step':1,'questions':[42],'completion_tokens':8,'rewards':[0.]*8,'mixed_group_count':0,
           'cap_count':1,'mean_reward':0.,'old_live_check_ticket_mean_abs_lprobs':.01,'old_live_values_checked':8,
           'updates':[{'inner_update':1,'grad_norm':0.,'kl_behavior_nats':0.,'clipped_token_fraction':0.}],
           'samples':[{'completion':[2],'finish_reason':'length' if i==0 else 'stop','advantage':0.} for i in range(8)]}
    check_step(row,1,[42],1024)
    with pytest.raises(ValueError, match='cap'):
        check_step(row | {'rewards':[1.]+[0.]*7},1,[42],1024)
