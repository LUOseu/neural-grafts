from turn37_native_deveval import arm_modes

def test_native_anchor_and_independent_sampled_single_paths():
    assert [name for name,_,_ in arm_modes('base')]==[
        'greedy_k1','sample_k1','sample_k4','sample_k8','sample_k12']
    assert [name for name,_,_ in arm_modes('peft')]==['greedy_k1','sample_k1','sample_k4']

def test_only_dpo_gets_exploratory_depth_extension():
    import pytest
    assert [name for name,_,_ in arm_modes('dpo',True)]==['sample_k8','sample_k12']
    with pytest.raises(ValueError,match='DPO'):
        arm_modes('peft',True)
