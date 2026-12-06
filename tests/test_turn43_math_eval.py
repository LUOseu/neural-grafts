import pytest

from turn43_math_eval import cells


def test_all_checkpoint_and_new_math_arms_share_six_frozen_cells():
    want = [(s,k,False) for s in (370633,390729,430733) for k in (8,12)]
    assert cells('turn43','base') == want
    for arm in ('last4_step015','full_step015','last4_step030','full_step030','last8','last14'):
        assert cells('turn43',arm) == want
    with pytest.raises(ValueError):
        cells('turn43','arbitrary')


def test_front_loaded_third_seed_and_remaining_profiles_partition_full_grid():
    expected = cells('turn43','full_step030')
    assert cells('first_two','full_step030') + cells('third','full_step030') == expected
    assert cells('third','base') == [(430733,8,False),(430733,12,False)]


def test_fresh_arm_profiles_include_greedy_and_both_original_k4_seeds_only():
    expected = [(370633,1,True),(370633,4,False),(390729,4,False)] + cells('turn43','base')
    for arm in ('base','last8','last14'):
        assert cells('turn43_new',arm)==expected
    with pytest.raises(ValueError):
        cells('turn43_new','full_step030')
