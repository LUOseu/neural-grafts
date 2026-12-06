import numpy as np
import pytest

from blackbox_archive import (
    ballot_category, ballot_matrix, first_fork, novel_rescue,
    pairwise_error, paired_error_contrast, vote_observables,
)


def row(q=0, member=0, answer='', correct=False, reward=.0, tokens=10, **more):
    return dict(q=q, member=member, answer=answer, correct=correct, reward=reward, tokens=tokens, **more)


def test_full_ballots_reconstruct_and_refuse_missing_or_duplicate():
    early = row(answer='7', correct=True)
    late = row(member=1, answer='6', reward=.1)
    receipt = {'k': 2, 'decoded_rows': [early], 'vote_identity': {'audit_rows': [late]}}
    assert ballot_matrix(receipt, 1) == [[early], [late]]
    with pytest.raises(ValueError):
        ballot_matrix(receipt, 2)
    with pytest.raises(ValueError):
        ballot_matrix(receipt | {'decoded_rows': [early, late]}, 1)


def test_archived_wrong_ballots_use_observables_only():
    assert ballot_category(row(tokens=1024), 1024) == 'cap_hit'
    assert ballot_category(row(reward=.01), 1024) == 'no_completed_answer_tag'
    assert ballot_category(row(reward=.10), 1024) == 'answer_tag_vote_rejected'
    assert ballot_category(row(answer='8', reward=.1), 1024) == 'legal_formula_wrong_target'
    assert ballot_category(row(answer='7', correct=True, tokens=1024), 1024) == 'correct'


def test_observables_use_full_ballots_and_distinguish_coverage_from_winner():
    ballots = [[row(answer='9', wrong=True)], [row(answer='9')], [row(answer='8', correct=True)]]
    summary = vote_observables(ballots, 1024, lambda _: '9')
    assert summary['coverage_pct'] == 100
    assert summary['aggregation_loss_pp'] == 100
    assert summary['wrong_valid_pair_answer_agreement'] == 1
    assert summary['answer_entropy_all_mean_bits'] == pytest.approx(.9182958)
    assert novel_rescue([False, True], [True, False], [True, False], [100, 101])['winner_rescue_source_ids'] == [100]
    assert novel_rescue([True], [False], [False], [100])['winner_rescue_pct'] is None


def test_pairwise_cofailure_and_pearson_report_distinct_statistics():
    correct = np.array([[False, False, True, True], [False, True, False, True], [False, False, True, True]])
    result = pairwise_error(correct)
    assert result['mean_joint_error'] == pytest.approx(1 / 3)
    assert result['mean_error_pearson'] == pytest.approx(1 / 3)
    assert pairwise_error(np.array([[True, True], [False, True]]))['pearson_pairs_defined'] == 0
    assert paired_error_contrast(correct, correct, 128)['pearson_delta_95'] == [0, 0]


def test_first_fork_uses_ids_and_marks_complete_common_prefix():
    assert first_fork([2, 4, 7], [2, 5, 7]) == (1, True)
    assert first_fork([2, 4], [2, 4, 7]) == (2, False)
    assert first_fork([2, 4], [2, 4]) == (2, False)


def test_raw_error_keeps_illegal_numbers_distinct_from_bad_format():
    from blackbox_archive import raw_error_category, repeated_tail

    item = {'numbers': [2, 4, 8]}
    raw = row(finish_reason='stop', text='<answer>2 + 4 + 2</answer>')
    assert raw_error_category(raw, item) == 'illegal_number_multiset'
    assert raw_error_category(raw | {'text': '<answer>2 + 4*</answer>'}, item) == 'malformed_formula'
    assert raw_error_category(raw | {'answer': '14'}, item) == 'legal_formula_wrong_target'
    assert raw_error_category(raw | {'finish_reason': 'length'}, item) == 'length_stopped'
    assert repeated_tail({'finish_reason': 'length', 'token_ids': [12, 7] * 3})
    assert not repeated_tail({'finish_reason': 'stop', 'token_ids': [12, 7] * 3})


def test_raw_trace_audits_exact_first_divergence_and_censoring():
    from blackbox_archive import raw_trace_diagnostics
    first = row(tokens=3, text='<think>test</think>', token_ids=[1, 2, 3], finish_reason='stop')
    other = first | {'token_ids': [1, 2, 4]}
    result = raw_trace_diagnostics([[first], [other]], [{'numbers': [1, 2]}])
    assert result['generated_pair_first_differing_token_zero_based']['p50'] == 2
    assert result['closed_think_body_chars']['p50'] == 4
    assert result['identical_or_prefix_censored_pairs'] == 0
    result = raw_trace_diagnostics([[first], [first]], [{'numbers': [1, 2]}])
    assert result['generated_pair_first_differing_token_zero_based']['n'] == 0
    assert result['identical_or_prefix_censored_pairs'] == 1


def test_closed_think_counts_observed_token_boundaries():
    from blackbox_archive import raw_trace_diagnostics
    from raw_blackbox_analysis import TokenSpans

    text = '<think>12</think>'
    config = {'decoder': {'type': 'ByteLevel'}, 'model': {'vocab': {'<think>1': 1, '2</think>': 2}},
              'added_tokens': []}
    sample = row(text=text, tokens=2, token_ids=[1, 2], finish_reason='stop')
    result = raw_trace_diagnostics([[sample]], [{'numbers': [1, 2]}], TokenSpans(config))
    assert result['closed_think_body_observed_tokens']['p50'] == 2
