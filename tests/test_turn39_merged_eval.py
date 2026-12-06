from turn39_merged_eval import cells_for,seed_book


def test_second_seed_is_reserved_for_core_comparisons():
    assert cells_for('k8','base')==[(370633,8,False),(370633,12,False),(390729,8,False)]
    assert cells_for('k8','last2')==[(370633,8,False),(390729,8,False)]
    assert cells_for('k8','last4')==[(370633,8,False)]


def test_seed_grids_align_nominal_slots_but_second_draw_is_disjoint():
    a=seed_book(64,4,370633)
    b=seed_book(64,8,370633)
    c=seed_book(64,4,390729)
    assert a==[x for x in b if x[1]<4]
    assert not set(x[2] for x in a)&set(x[2] for x in c)
