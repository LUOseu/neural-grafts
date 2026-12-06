from turn37_deveval import make_tickets, first_slot_rows, eos_ids


def test_q_slot_seeds_are_repeatable_between_vote_depths():
    a = make_tickets(6, 4)
    b = make_tickets(6, 12)
    assert a == [x for x in b if x[1]<4]
    assert len({z for _,_,z in b}) == 72


def test_sampled_k1_is_exact_first_slot_prefix():
    rows = [{'q':0,'slot':0},{'q':0,'slot':1},{'q':1,'slot':0}]
    assert first_slot_rows(rows) == [rows[0],rows[2]]


def test_multiple_eos_ids_are_supported():
    assert eos_ids([1,2]) == {1,2}
    assert eos_ids(1) == {1}
