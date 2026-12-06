import pytest

from level5_dense_banks import partition_dense_prefix_banks
from level5_dev_v4 import bank_signatures


def shared_fixture(*, many_ids=100, first_short=None):
    return {'questions': [
        [{'q': q, 'member': slot, 'token_ids': [slot+1] * (
            first_short if q == slot == 0 and first_short is not None else many_ids),
          'outcomes': {'2048': {'pre_boxed_step': (first_short if q == slot == 0 and first_short is not None else many_ids-4), 'normalized_correct': bool(q%2)}}}
         for slot in range(4)] for q in range(64)]}


def test_dense_banks_balance_full_questions_span_and_disjoin():
    shared = shared_fixture()
    fit, audit, metadata = partition_dense_prefix_banks(shared)
    for bank, slots, parity, name in ((fit, (1,3), 0,'calibration'), (audit,(1,3),1,'audit')):
        assert len(bank_signatures(bank)) == 2_048
        assert all(len(positions) == 16 and positions[0] < 10 and positions[-1] > 86
                   and ids[0] in slots and all(0<p<=96 and p%2==parity for p in positions)
                   for _, ids, positions in bank)
        assert metadata['banks'][name]['positions'] == 2_048
        assert metadata['banks'][name]['min_positions_per_question'] == 32
    assert bank_signatures(fit).isdisjoint(bank_signatures(audit))
    assert all((q,ids,[p+1 for p in offsets])==neighbor for (q,ids,offsets),neighbor in zip(fit,audit))
    for row in shared['questions'][0]:
        del row['outcomes']['2048']['normalized_correct']
    assert partition_dense_prefix_banks(shared)==(fit,audit,metadata)


def test_short_trace_redistributes_within_predeclared_slots():
    fit, _, metadata=partition_dense_prefix_banks(shared_fixture(first_short=3))
    assert [len(p) for q,_,p in fit if q==0]==[1,31]
    assert metadata['banks']['calibration']['positions'] == 2_048
    assert metadata['banks']['calibration']['slot_positions']['0'] < 1_024


def test_identical_traces_preserve_uniqueness_and_report_shortfall():
    shared=shared_fixture(many_ids=25)
    shared['questions'][0][2]['token_ids']=shared['questions'][0][0]['token_ids']
    fit, _, metadata=partition_dense_prefix_banks(shared, positions_per_question=64)
    assert len({ids[0] for _,ids,_ in fit}) == 2
    signatures=bank_signatures(fit)
    assert len(signatures)==sum(len(p) for _,_,p in fit)
    assert metadata['banks']['calibration']['under_target_questions']==64


def test_bank_declines_missing_questions_or_required_slots():
    shared=shared_fixture()
    shared['questions'][0].pop()
    with pytest.raises(ValueError,match='frozen slots'):
        partition_dense_prefix_banks(shared)
    with pytest.raises(ValueError,match='even'):
        partition_dense_prefix_banks(shared_fixture(), positions_per_question=31)
