import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from raw_blackbox_analysis import TokenSpans, classify, first_split, first_arithmetic_move


def test_error_taxonomy_separates_operands_arithmetic_syntax_and_truncation():
    question = {'numbers': [2, 2, 4], 'target': 16}
    base = {'correct': False, 'finish_reason': 'stop', 'tokens': 40, 'token_ids': list(range(40)), 'answer': ''}
    assert classify(base | {'text': '<answer>2+4+4</answer>'}, question, 1024)['category'] == 'number_use'
    assert classify(base | {'text': '<answer>2/(2-4)</answer>', 'answer': '-1'}, question, 1024)['category'] == 'arithmetic'
    assert classify(base | {'text': '<answer>2/(4-)</answer>'}, question, 1024)['category'] == 'format_or_abstention'
    assert classify(base | {'text': '<think>2+4', 'finish_reason': 'length'}, question, 1024)['category'] == 'truncation_or_repetition'
    assert classify(base | {'text': '<answer>2 + 2 * 4</answer>', 'finish_reason': 'length', 'answer': '10'}, question, 1024)['category'] == 'arithmetic'


def test_split_position_and_early_compute_action_are_explicit():
    assert first_split([1, 2, 3], [1, 2, 4]) == (2, 'different_token')
    assert first_split([1, 2, 3], [1, 2]) == (2, 'shorter_end')
    assert first_split([1, 2, 3], [1, 2, 3]) == (3, 'identical')
    assert first_arithmetic_move('<think>2 + 5 = 7</think><answer>5*2</answer>') == '2+5'
    assert first_arithmetic_move('<answer>5*2</answer>') is None


def test_think_token_lengths_count_original_tokens_intersecting_body():
    spans = TokenSpans({'decoder': {'type': 'ByteLevel'},
                        'model': {'vocab': {'<think>': 0, '7+': 1, '8</': 2, 'think>': 3}},
                        'added_tokens': [{'id': 4, 'special': True}]})
    assert spans.think_span({'text': '<think>7+8</think>', 'token_ids': [0, 1, 2, 3, 4]}, (7, 10)) == 2
    assert spans.think_span({'text': '<think>8</think>', 'token_ids': [0, 1, 2, 3, 4]}, (7, 8)) is None
