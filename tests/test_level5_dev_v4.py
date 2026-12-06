import pytest

from level5_dev_v4 import bank_signatures, partition_prefix_banks


def fake_shared():
    return {'questions': [[{'q': q, 'member': slot, 'token_ids': [slot+10]*30,
                            'outcomes': {'2048': {'pre_boxed_step': 22, 'normalized_correct': bool(q % 2)}}}
                           for slot in range(4)] for q in range(64)]}


def test_two_balanced_banks_keep_questions_but_disjoin_exact_prefixes():
    shared = fake_shared()
    calibration, audit = partition_prefix_banks(shared)
    for bank, parity, slots in ((calibration,0,{10,11}),(audit,1,{12,13})):
        signatures = bank_signatures(bank)
        assert len(signatures)==256
        assert {q for q,_ in signatures}==set(range(64))
        for q, token_ids, offsets in bank:
            assert token_ids[0] in slots and len(offsets)==2
            assert len({position for position in offsets})==2
            assert all(position % 2==parity and 1<=position<=22 for position in offsets)
    assert bank_signatures(calibration).isdisjoint(bank_signatures(audit))
    for row in shared['questions'][0]:
        row['outcomes']['2048']['normalized_correct'] = False
    assert partition_prefix_banks(shared)==(calibration,audit)


def test_bank_does_not_replace_prespecified_slots_if_record_is_missing():
    shared=fake_shared()
    shared['questions'][0].pop(1)
    with pytest.raises(ValueError,match='frozen draw slots'):
        partition_prefix_banks(shared)


def test_residual_v4_uses_frozen_positive_layer14_only(monkeypatch):
    import numpy as np
    import level5_dev_v4_residual as residual

    expected=np.array([3.,2.,1.])
    sites={14:[] ,27:[]}

    def fitted(_rows,payload):
        assert payload == {14:sites[14]}
        return {'l14_positive':{14:expected}, 'l14_negative':{14:-expected}}, {'fit':'support'}

    monkeypatch.setattr(residual,'reasoning_candidates',fitted)
    action,basis=residual.initial_residual([],sites)
    np.testing.assert_array_equal(action['steering'][14],expected)
    assert basis=={'fit':'support'}
