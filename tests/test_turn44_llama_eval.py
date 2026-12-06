from turn44_llama_eval import MODES, certainty_tie_correct, ticket_grid


def test_primary_seed_and_same_request_slots_across_k():
    assert MODES == (('greedy_k1', 1, True), ('sample_k4', 4, False),
                     ('sample_k8', 8, False), ('sample_k12', 12, False))
    small = ticket_grid(2, 4)
    large = ticket_grid(2, 12)
    assert small == [item for item in large if item[1] < 4]
    assert small[:2] == [(0, 0, 370633), (0, 1, 374729)]


def vote(answer, score, correct=False):
    return {'answer': answer, 'pre_boxed_self_certainty': score, 'correct': correct}


def test_certainty_is_only_a_tiebreak_and_preserves_first_order_for_missing_scores():
    assert not certainty_tie_correct([vote('a', .2), vote('a', .3), vote('b', .9, True)])
    assert certainty_tie_correct([vote('a', .2), vote('b', .9, True)])
    assert not certainty_tie_correct([vote('a', None), vote('b', None, True)])
    assert not certainty_tie_correct([vote('', .9)])
