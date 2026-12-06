from turn38_zero_preempt_eval import safe_window, repeats, diagnostic_cells


def test_capacity_accounts_for_entire_request_and_allocator_headroom():
    assert safe_window(7800,16,450,2048,64)==48
    assert safe_window(12800,16,450,2048,64)==64


def test_repetition_rule_threshold_and_period():
    assert repeats(list(range(6))*20)
    assert not repeats(list(range(6))*10)
    assert not repeats(list(range(200)))


def test_k12_is_tested_first_for_both_models():
    assert diagnostic_cells()[:2]==[('dpo',12),('base',12)]


def test_depth_profiles_keep_all_arms_under_same_mode_schedule():
    from turn38_zero_preempt_eval import matrix_cells
    specs={'base':{},'exit32':{}}
    assert matrix_cells(specs,'high')==[
        ('base','sample_k8',8,False),('exit32','sample_k8',8,False),
        ('base','sample_k12',12,False),('exit32','sample_k12',12,False)]
    assert len(matrix_cells(specs,'low'))==6
