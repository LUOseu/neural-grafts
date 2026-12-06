import numpy as np
import pytest

from joint_parameter_token_analysis import dispersion, separation, variance_panel


def test_anova_exact_and_finite_draw_correction():
    y = np.array([[[1, 1], [0, 1]], [[1, 0], [1, 0]]])
    result = variance_panel(y, deterministic=False)
    assert result['empirical']['total_variance'] == pytest.approx(
        result['empirical']['between_experts'] + result['empirical']['within_expert'])
    assert result['statistics']['within_decode']['mean'] == pytest.approx(.125)
    assert result['statistics']['between_experts']['mean'] == pytest.approx(.125)
    assert result['statistics']['cross_expert_covariance_over_questions']['mean'] == pytest.approx(-.125)


def test_single_draw_keeps_between_within_unidentified_unless_greedy():
    y = np.array([[[0, 1, 0]], [[1, 1, 0]]])
    noise = variance_panel(y, deterministic=False)
    assert noise['statistics']['between_experts'] is None and noise['statistics']['within_decode'] is None
    assert noise['statistics']['cross_expert_covariance_over_questions'] is not None
    deterministic = variance_panel(y, deterministic=True)
    assert deterministic['statistics']['within_decode']['mean'] == 0
    assert deterministic['statistics']['between_experts']['mean'] == pytest.approx(1 / 12)
    assert variance_panel(y[:1], deterministic=False)['statistics']['between_experts']['mean'] == 0


def ballot(answer, correct=False):
    return {'answer': answer, 'correct': correct}


def test_dispersion_uses_normalized_valid_wrong_answers_and_preserves_abstentions():
    result = dispersion([ballot('bad'), ballot('bad'), ballot('another'), ballot(''), ballot('gold', True)])
    assert result['top_wrong_over_all_votes'] == .4
    assert result['top_wrong_given_valid_wrong'] == pytest.approx(2/3)
    assert result['abstentions'] == 1
    assert dispersion([ballot(''), ballot('gold', True)])['wrong_entropy_bits'] is None


def test_core_and_matched_expert_unlock():
    base = {'answers': [[ballot('b')], [ballot('b')]], 'winners': [False]}
    greedy = {'answers': [[ballot('b')], [ballot('d')]], 'winners': [False],
              'experts': [5, 2], 'temperature': 0.0}
    warm = {'answers': [[ballot('c')], [ballot('g', True)], [ballot('g', True)]],
            'winners': [True], 'experts': [2, 2, 5], 'temperature': .3}
    output = separation(base, greedy, warm, [99])
    assert output['quadrants']['00'] == {'questions': 1, 'warm_wins': 1}
    row = output['core_rows'][0]
    assert row['source_row_id'] == 99 and row['matched_expert_releases'] == [2, 5]
    assert row['warm_minus_base']['gold_minus_top_wrong_votes'] == 3


def test_base_repeated_draws_reference_measures_same_model_shared_difficulty():
    y = np.array([[[1, 0, 1, 0], [1, 0, 1, 0]]])
    result = variance_panel(y)
    stats = result['statistics']
    assert stats['cross_expert_covariance_over_questions'] is None
    assert stats['same_expert_covariance_over_questions']['mean'] == pytest.approx(.25)


def test_margin_classifies_worst_case_ties_and_abstentions():
    from joint_parameter_token_analysis import margin_audit

    all_rows = [
        [ballot('g', True), ballot('g', True), ballot(''), ballot('w')],
        [ballot('w'), ballot('w'), ballot(''), ballot('g', True)],
        [ballot('g', True), ballot('g', True), ballot(''), ballot('w')]]
    summary = margin_audit(all_rows, [False, True, False, False], [1, 2, 1])
    assert summary['positive_margin'] == 0
    assert summary['gold_eligible_ties'] == 3 and summary['tie_wins'] == 1
    assert summary['all_abstentions'] == 1
    assert summary['worst_case_accuracy_pct'] == 0
    assert summary['best_case_accuracy_pct'] == 75


def test_cross_covariance_difference_resamples_shared_questions():
    from joint_parameter_token_analysis import compare_cross_covariance

    base = np.array([[[0, 0, 1, 1], [0, 0, 1, 1]]])
    pair = np.array([[[0, 0, 1, 1]], [[1, 1, 0, 0]]])
    stats = compare_cross_covariance(pair, base, reps=300)
    assert stats['candidate_cross'] == pytest.approx(-.25)
    assert stats['base_same'] == pytest.approx(.25)
    assert stats['delta_candidate_minus_base'] == pytest.approx(-.5)
    assert stats['paired_question_bootstrap_95'][1] <= 0
