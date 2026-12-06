from locked_countdown_verdict import gate_checks


def test_interior_gate_requires_paired_advantage_over_both_endpoints_and_k50():
    base20 = [True] * 150 + [False] * 106
    winner = [True] * 190 + [False] * 66
    endpoints = {f'{family}_20x1{suffix}': {'experts': 20, 'accuracy_pct': 58.59, 'winner_correct': base20}
                 for family in ('top', 'random', 'tandem') for suffix in ('', '_greedy')}
    passing = {'accuracy_delta_pp': 15.625, 'exact_two_sided_p': 1e-7}
    row = {'experts': 5, 'temperature': .3, 'winner_correct': winner, 'versus_archived_base_k50': passing,
           'versus_base_1x20': passing}
    grid = endpoints | {'base_1x20': {'experts': 1, 'winner_correct': base20}, 'tandem_5x4': row}
    checks, recipe = gate_checks({}, grid, 'tandem_5x4', {})
    assert recipe['rule'] == 'tandem_5x4' and checks['interior']['passes']
    grid['top_20x1'] = {'experts': 20, 'accuracy_pct': 74.22, 'winner_correct': winner}
    checks, recipe = gate_checks({}, grid, 'tandem_5x4', {})
    assert recipe is None and not checks['interior']['passes']


def test_tuning_gate_needs_fixed_temperature_control_and_live_base():
    old = [True] * 150 + [False] * 106
    new = [True] * 190 + [False] * 66
    arm = {'rule': 'top_20x1', 'temperature': .7, 'winner_correct': new, 'weight_rule': 'uniform',
           'versus_live_base_k50': {'accuracy_delta_pp': 15.625, 'exact_two_sided_p': 1e-7}}
    matched = {'top': {'greedy': {'winner_correct': old}}}
    grid = {'base_1x20': {'winner_correct': old}}
    checks, recipe = gate_checks({'top': arm}, grid, None, matched)
    assert recipe['temperature'] == .7 and checks['top']['passes']
    checks, recipe = gate_checks({'top': arm}, grid, None, {})
    assert recipe is None and not checks
