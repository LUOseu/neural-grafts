from base_redraw_novel_rescue import prefix_questions


def test_prefix_uses_stored_temperature_and_causal_slots():
    receipt = {'temperature': .3, 'k': 3, 'questions': [{'q': 0}], 'vote_identity': {'audit_rows': []},
               'decoded_rows': [{'q': 0, 'member': i, 'answer': answer, 'correct': answer == 'a', 'tokens': 7}
                                for i, answer in enumerate(('a', 'b', 'b'))]}
    assert prefix_questions(receipt, 1) == [{'q': 0, 'correct': True, 'full_answer_coverage': True}]
    assert prefix_questions(receipt, 3) == [{'q': 0, 'correct': False, 'full_answer_coverage': True}]
