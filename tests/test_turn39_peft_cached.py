from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from turn39_peft_full_scale import GRID, TARGET
from turn39_peft_cached import cache_inputs, narrow_scale, tail_indices


def test_full_reuse_grid_targets_the_new_band_without_fractional_alpha():
    assert TARGET==(.007,.012)
    assert 1. in GRID
    assert all((16*s).is_integer() for s in GRID)


def test_actual_predictive_input_plan_deduplicates_prebox_kl_and_train():
    train={'q':([1,2],{0:[4,5,6],1:[4,5,9]},[(0,1)])}
    audit=[(0,0,[0,2],[1,2],[4,5,6]),(1,0,[0,1],[7,8],[9,10])]
    assert cache_inputs(train,audit)==[(7,8,9),(1,2,4,5)]


def test_tail_targets_and_heldout_kl_choice_are_explicit():
    assert tail_indices('last2_cached')==(26,27)
    assert tail_indices('last4_cached')==(24,25,26,27)
    assert narrow_scale({1.:.006,2.:.02,1.5:.009})==1.5
    assert narrow_scale({1.:.14,1.5:.02,.5:.06})==1.5
    assert narrow_scale({1.:.15,.5:.06}) is None
