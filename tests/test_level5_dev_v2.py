import numpy as np
import pytest

from level5_dev_v2 import CalibrationBlocked, as_steering, require_teacher_gate


def test_residual_vectors_are_wrapped_exactly_once():
    vector=np.ones(3)
    action=as_steering({14:vector})
    assert action=={'steering':{14:vector}}
    assert as_steering({})=={}
    with pytest.raises(ValueError):
        as_steering(action)


def test_weak_teacher_or_unverified_noise_never_enters_free_generation():
    valid={'eligible':True,'matched':True,'noise_floor_verified':True}
    assert require_teacher_gate(valid,valid)
    for bad in ('eligible','matched','noise_floor_verified'):
        weak=valid|{bad:False}
        with pytest.raises(CalibrationBlocked):
            require_teacher_gate(valid,weak)


def test_reuse_reads_original_and_rejects_tampered_receipts(tmp_path):
    from formal_discovery import atomic_json, digest
    from level5_dev_v2 import copy_verified_stage

    original=tmp_path/'original'
    out=tmp_path/'reused'
    atomic_json(original/'contract.json',{'action':'base'})
    ballot=original/'receipts'/'00_0000.json'
    atomic_json(ballot,{'rows':[]})
    atomic_json(original/'summary.json',{'status':'COMPLETE',
        'contract_sha256':digest(original/'contract.json'),'receipt_sha256':{ballot.name:digest(ballot)}})
    atomic_json(original/'progress.json',{'status':'COMPLETE'})
    expected=digest(original/'summary.json')
    assert copy_verified_stage(original,out)==expected
    assert not (out/'progress.json').exists()
    assert digest(original/'summary.json')==expected
    ballot.write_text('{}')
    with pytest.raises(ValueError,match='Modified reuse receipt'):
        copy_verified_stage(original,out)
