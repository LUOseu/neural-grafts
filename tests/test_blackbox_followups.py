from blackbox_followups import clears_gate


def test_followups_require_all_predeclared_point_contrasts():
    fields = ('versus_best_pure_weight', 'versus_base_1x20', 'versus_archived_base_k50')
    result = {'interior_gate_contrasts': {field: {'accuracy_delta_pp': 1.0} for field in fields}}
    assert clears_gate(result)
    result['interior_gate_contrasts']['versus_best_pure_weight']['accuracy_delta_pp'] = 0
    assert not clears_gate(result)
    assert not clears_gate({'interior_gate_contrasts': {}})
