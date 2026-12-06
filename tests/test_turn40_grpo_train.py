import math
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from turn40_grpo_train import eligible_manifest, group_advantages, optimizer_plan, layer_targets, smoke_plan


def test_group_advantages_handle_tied_groups_and_are_centered():
    assert group_advantages([0]*8) == [0.]*8
    values = group_advantages([1,1,0,0,0,0,0,0])
    assert sum(values) == pytest.approx(0.)
    assert values[0] / -values[-1] == pytest.approx(3)
    assert math.isclose(sum(x*x for x in values)/7,1,rel_tol=.001)


def test_support_plan_covers_all_before_any_reuse():
    groups = optimizer_plan(120,24,5,128)
    assert len(groups) == 24
    assert sorted(i for batch in groups for i in batch) == list(range(120))
    assert all(len(batch)==5 for batch in groups)


def test_only_support_manifest_and_exact_layer_targets():
    assert eligible_manifest({'support':[{'id':1},{'id':2}]},2) == [{'id':1},{'id':2}]
    with pytest.raises(ValueError):
        eligible_manifest({'support':[{'id':1}],'test':[]},1)
    with pytest.raises(ValueError):
        eligible_manifest({'support':[{'id':1},{'id':1}]},2)
    assert layer_targets('last2',28)==[26,27]
    assert layer_targets('last4',28)==[24,25,26,27]
    assert layer_targets('last8',28)==list(range(20,28))
    assert layer_targets('last14',28)==list(range(14,28))
    assert layer_targets('full',28) is None


def test_smoke_override_is_restricted_to_two_distinct_support_ids():
    rows = [{'id':'q1'},{'id':'q2'},{'id':'q3'}]
    assert smoke_plan(rows,['q3','q1'],2,1) == [[2],[0]]
    with pytest.raises(ValueError):
        smoke_plan(rows,['q3','q1'],30,8)
    with pytest.raises(ValueError):
        smoke_plan(rows,['q3','outside'],2,1)


def test_countdown_smoke_ids_are_cli_strings():
    rows = [{'source_row_id':186},{'source_row_id':187}]
    assert smoke_plan(rows,['187','186'],2,1) == [[1],[0]]


def test_policy_kl_safety_rejects_invalid_and_over_limit_values():
    from turn40_grpo_train import policy_kl_stops

    assert not policy_kl_stops(.149,.15)
    assert not policy_kl_stops(.15,.15)
    assert policy_kl_stops(.151,.15)
    assert policy_kl_stops(float('nan'),.15)
    assert policy_kl_stops(float('inf'),None)


def test_early_stop_seals_only_written_step_receipts(tmp_path):
    from turn40_grpo_train import seal_step_receipts
    from formal_discovery import digest

    receipt = tmp_path/'step_001.json'
    receipt.write_text('{"step":1,"kl_breach":{"nats":0.155}}')
    assert seal_step_receipts(tmp_path,[{'step':1}]) == {receipt.name:digest(receipt)}


def test_mid_checkpoint_binds_completed_step_and_commits_atomically(tmp_path):
    from types import SimpleNamespace
    from formal_discovery import digest, read_json
    from turn40_grpo_train import save_mid_checkpoint

    def save_adapter(folder,safe_serialization):
        assert safe_serialization
        folder.mkdir()
        (folder/'adapter_model.safetensors').write_text('adapter')

    train_state = {'optimizer': {'step': 48}}
    torch = SimpleNamespace(save=lambda state,path:path.write_text(repr(state)))
    model = SimpleNamespace(save_pretrained=save_adapter)
    (tmp_path/'contract.json').write_text('{}')
    (tmp_path/'step_012.json').write_text('{"step":12}')
    target = save_mid_checkpoint(torch,model,tmp_path,12,train_state)
    manifest = read_json(target/'manifest.json')
    assert target.name=='step_012' and not (tmp_path/'checkpoints/peft').exists()
    assert manifest['step_receipt_sha256']==digest(tmp_path/'step_012.json')
    assert manifest['files_sha256']['peft/adapter_model.safetensors']==digest(target/'peft/adapter_model.safetensors')
    assert str(train_state)==(target/'training_state.pt').read_text()
    with pytest.raises(FileExistsError):
        save_mid_checkpoint(torch,model,tmp_path,12,train_state)


def test_first_gradient_energy_retains_raw_layers_and_factor_breakdown():
    from turn40_grpo_train import TARGETS, gradient_energy

    observed = [(f'base_model.model.model.layers.{layer}.{projection}.lora_{factor}.default.weight',
                 float(layer+1) if projection=='q_proj' and factor=='B' else 0.)
                for layer in range(2) for projection in TARGETS for factor in 'AB']
    result = gradient_energy(observed,2)
    assert result['total_squared_norm']==3.
    assert result['layers'][0]['energy_fraction']==pytest.approx(1/3)
    assert result['layers'][1]['factor_squared_norm']=={'A':0.,'B':2.}
    assert result['tail_energy_fraction']=={'1':pytest.approx(2/3),'2':1.}
    with pytest.raises(ValueError,match='projections'):
        gradient_energy(observed[:-1],2)


def test_cached_tail_checkpoint_recomputes_only_selected_layers_with_same_arguments():
    from types import SimpleNamespace
    from turn39_peft_cached import consume_tail

    visited=[]
    def checkpoint(fn,states,*,use_reentrant,**kwargs):
        assert use_reentrant is False
        visited.append(kwargs['offset'])
        return fn(states,**kwargs)

    body=SimpleNamespace(layers=[lambda h,offset:(h-offset,),lambda h,offset:(h+offset,),lambda h,offset:(h*offset,)],
                         norm=lambda h:h*2)
    assert consume_tail(body,1,10,{'offset':3})==78
    assert consume_tail(body,1,10,{'offset':3},checkpoint=checkpoint)==78
    assert visited==[3,3]
