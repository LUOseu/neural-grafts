import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stratified_readout_audit import score_summary, structure


def test_outcome_strata_and_margin_use_chronological_uniform_answer_groups():
    assert structure(['a', 'a'], [True, True])['stratum'] == 'all_correct'
    assert structure(['', 'w'], [False, False])['stratum'] == 'all_wrong'
    ordered = structure(['w', 'c', 'z', 'c', 'w'], [False, True, False, True, False])
    assert ordered['stratum'] == 'mixed_agg_loss'
    assert ordered['plurality_margin'] == 0
    assert ordered['winners'] == ['w', 'c']
    assert structure(['c', 'w', 'c'], [True, False, True])['stratum'] == 'mixed_mv_win'


def test_missing_confidence_is_reported_separately_and_tied_scores_are_halved():
    score = score_summary([2., None, 2., 1.], [True, True, False, False], ['c','c','w','w'], 'w')
    assert score['finite'] == 3
    assert score['auc'] == .75
    assert score['correct_minus_top_wrong_mean'] == .5
    assert score['correct_finite'] == 1
    assert score_summary([2., None], [True, False], ['c', 'w'], 'w')['auc'] is None


def test_disjoint_strata_only_measure_mixed_other_half():
    from stratified_readout_audit import cross_slots

    rows = [{'answer': a, 'correct': a == 'c'} for a in ('w', 'c', 'c', 'w')]
    reversed_rows = [{'answer': a, 'correct': a == 'c'} for a in ('c', 'c', 'w', 'w')]
    trace = [{'score': t} for t in (0., 4., 2., 3.)]
    check = cross_slots([rows, reversed_rows], [trace, trace], ('score',))
    assert check['directions']['even_stratifies_odd_scores']['mixed_agg_loss']['questions'] == 1
    assert check['directions']['odd_stratifies_even_scores']['mixed_mv_win']['questions'] == 2
    assert check['combined']['mixed_agg_loss']['score']['by_question'] == {'0': 1.}


def test_change_tie_audit_separates_vote_tie_from_correction_and_validates_destination():
    from stratified_readout_audit import winner_change_summary

    rows = [
        {'plurality_margin': 0, 'policies': {'reader': {'ties_broken_within_top': True, 'correctness_delta': -1}}},
        {'plurality_margin': 0, 'policies': {'reader': {'ties_broken_within_top': False, 'correctness_delta': 1}}},
        {'plurality_margin': 2, 'policies': {'reader': {'ties_broken_within_top': False, 'correctness_delta': 0}}},
    ]
    assert winner_change_summary(rows, 'reader') == {
        'strict_top_vote_ties': 2, 'within_tied_original_leaders': 1,
        'changed_answers': 3, 'correctness_changes': 2, 'correctness_changes_within_tied_original_leaders': 1,
    }
