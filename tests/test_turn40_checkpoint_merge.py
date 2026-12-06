import pytest
from turn40_checkpoint_merge import parse_key, verify_targets, PROJECTIONS

def test_all_seven_exact_projections_and_native_names():
    names=[f'base_model.model.model.layers.{l}.{part}.{p}.lora_A.weight'
           for l in (26,27) for part,projections in PROJECTIONS.items() for p in projections]
    records=[parse_key(name) for name in names]
    assert len(records)==14 and verify_targets(records,28,'last2')==[26,27]
    assert parse_key('base_model.model.model.layers.26.mlp.gate_proj.lora_B.weight')[0]=='model.layers.26.mlp.gate_proj.weight'
    with pytest.raises(ValueError): verify_targets(records[:-1],28,'last2')
    with pytest.raises(ValueError): parse_key('base_model.model.model.layers.26.mlp.q_proj.lora_B.weight')
