from turn38_math_pairs import balanced_pairs


def ticket(slot,length,good,reason='stop',answer='value:3'):
    return {'slot':slot,'token_ids':[1]*length,'correct':good,'finish_reason':reason,'answer':answer}


def test_balanced_cartesian_pairs_are_unique_included_full_and_bounded():
    rows=[ticket(0,30,True),ticket(1,31,True),ticket(2,50,True),ticket(3,32,False),ticket(4,51,False),
          ticket(5,32,False,'length'),ticket(6,1600,True)]
    pairs=balanced_pairs(rows)
    assert len(pairs)==6
    assert set(tuple(x) for x in pairs)=={(g,b) for g in range(3) for b in (3,4)}
    assert len({tuple(x) for x in pairs}) == len(pairs)
