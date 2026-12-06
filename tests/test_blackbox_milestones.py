import pytest

from blackbox_milestones import check_rescue, migration_gate


def ballot(q, correct, hit):
    return {'q': q, 'correct': correct, 'full_answer_coverage': hit}


def test_novel_rescue_counts_winners_only_on_zero_hit_and_keeps_losses():
    base = [ballot(0, False, False), ballot(1, False, False), ballot(2, True, True), ballot(3, False, True)]
    method = [ballot(0, True, True), ballot(1, False, True), ballot(2, False, True), ballot(3, True, True)]
    result = check_rescue(base, method)
    assert result['winner_novel_rescue_qids'] == [0]
    assert result['any_ballot_novel_rescue_qids'] == [0, 1]
    assert result['winner_novel_rescue_pct'] == 50
    assert result['paired']['lost'] == 1
    with pytest.raises(ValueError):
        check_rescue(base, method[::-1])


def test_migration_requires_gain_center_change_and_a_rescue():
    summary = {'arms': {'adaptive': {'center_terms': [[4, .001]]}},
               'test_tandem10_adaptive_minus_static': {'accuracy_delta_pp': 2.5}}
    assert migration_gate(summary, {'winner_novel_rescue_qids': [3, 8]}, {'winner_novel_rescue_qids': [3, 6]})['eligible']
    assert not migration_gate(summary, {'winner_novel_rescue_qids': []}, {'winner_novel_rescue_qids': [3]})['eligible']
    summary['test_tandem10_adaptive_minus_static']['accuracy_delta_pp'] = 0
    assert not migration_gate(summary, {'winner_novel_rescue_qids': [5]}, {'winner_novel_rescue_qids': [3]})['eligible']


def test_factorial_summary_reads_original_seed2861_selection_field(tmp_path):
    from blackbox_milestones import factorial_summary
    from formal_discovery import atomic_json

    path = tmp_path/'summary.json'
    rows = [
        {'name': 'tandem_5x4', 'experts': 5, 'temperature': .3, 'accuracy_pct': 100, 'winner_correct': [True, True]},
        {'name': 'top_20x1', 'experts': 20, 'temperature': .3, 'accuracy_pct': 50, 'winner_correct': [False, True]},
        {'name': 'top_20x1_greedy', 'experts': 20, 'temperature': 0, 'accuracy_pct': 0, 'winner_correct': [False, False]},
    ]
    atomic_json(path, {'dev_selected_interior': 'tandem_5x4', 'results': rows})
    recovered = factorial_summary(path)
    assert recovered['primary_interior'] == 'tandem_5x4'
    assert recovered['weight_endpoints']['versus_greedy_only']['accuracy_delta_pp'] == 100.
    atomic_json(path, {'primary_interior': 'top_20x1', 'dev_selected_interior': 'tandem_5x4', 'results': rows})
    assert factorial_summary(path)['primary_interior'] == 'top_20x1'
