from turn40_math_eval import rl_cells

def test_all_fitted_policies_run_both_core_seeds():
    for arm in ('last2','last4','full'):
        assert rl_cells('low',arm)==[(370633,1,True),(370633,4,False),(390729,4,False)]
        assert rl_cells('k8',arm)==[(370633,8,False),(390729,8,False)]
        assert rl_cells('k12',arm)==[(370633,12,False)]


def test_same_card_original_policy_anchors_every_budget_reduction():
    assert rl_cells('low','base')[-1]==(370633,12,False)
    assert rl_cells('k8','base')[-1]==(370633,12,False)
