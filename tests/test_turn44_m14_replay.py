import pytest

from turn44_m14_replay import cells


def test_replay_binds_only_designated_checkpoint_and_native_seed_grid():
    expected=[(s,k,False) for s in (370633,390729,430733) for k in (8,12)]
    assert cells('turn44_m14_replay','last14_step015')==expected
    assert cells('turn44_m14_replay','base')==expected
    with pytest.raises(ValueError):
        cells('turn44_m14_replay','last14')
