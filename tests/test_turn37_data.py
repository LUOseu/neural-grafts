from turn37_data import assign_calibration, choose_pairs


def row(slot, length, correct, *, reason='stop', answer='value:1'):
    return {'slot':slot,'token_ids':[0]*length,'correct':correct,'answer':answer,'finish_reason':reason}


def test_pairs_keep_full_valid_records_and_minimize_length_gap():
    rows = [row(0,165,True),row(1,162,False),row(2,330,True),row(3,900,False),
            row(4,331,False,reason='length'),row(5,340,False,answer=''),row(6,1537,False)]
    assert choose_pairs(rows) == [[0,1],[2,3]]


def test_calibration_fixed_q_identity_and_strata():
    groups = ['mixed']*53+['positive']*31+['negative']*36
    cal = assign_calibration(groups)
    assert len(cal)==24 and cal==assign_calibration(groups)
    assert [sum(groups[q]==name for q in cal) for name in ('mixed','positive','negative')]==[11,6,7]
