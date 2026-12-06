import pytest

from countdown_verify_first import verify_first


def test_verify_first_returns_public_target_and_charges_every_preceding_attempt():
    questions = [{'source_row_id': 12, 'target': 7, 'numbers': [3, 4]},
                 {'source_row_id': 17, 'target': 9, 'numbers': [2, 5]}]
    attempts = [[{'q': 0, 'answer': '', 'correct': False, 'tokens': 2},
                 {'q': 1, 'answer': '7', 'correct': False, 'tokens': 3}],
                [{'q': 0, 'answer': '7', 'correct': True, 'tokens': 5},
                 {'q': 1, 'answer': '', 'correct': False, 'tokens': 7}],
                [{'q': 0, 'answer': '6', 'correct': False, 'tokens': 11},
                 {'q': 1, 'answer': '', 'correct': False, 'tokens': 13}]]
    predicate = lambda vote, visible: bool(vote) and float(vote) == visible['target']
    output = verify_first(attempts, questions, predicate)
    assert output['accuracy_pct'] == 50
    assert output['mean_calls'] == 2.5
    assert output['generated_tokens'] == 30
    assert output['full_generated_tokens'] == 41
    assert output['zero_flips_vs_complete_verify_first'] == 0
    assert [row['winning_answer'] for row in output['by_question']] == ['7', None]
    assert [row['prefix_tokens'] for row in output['by_question']] == [7, 23]


def test_replay_checks_legacy_judge_and_question_order():
    questions = [{'source_row_id': 10, 'target': 5, 'numbers': [2, 3]}]
    attempt = {'q': 0, 'answer': '5', 'correct': False, 'tokens': 3}
    predicate = lambda vote, visible: True
    with pytest.raises(ValueError, match='judge'):
        verify_first([[attempt]], questions, predicate)
    with pytest.raises(ValueError, match='ordered'):
        verify_first([[attempt | {'q': 1}]], questions, predicate)
