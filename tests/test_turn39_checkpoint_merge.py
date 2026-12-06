from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from turn39_checkpoint_merge import overlay_inventory, parse_lora_key, validate_layers


def test_native_keys_parse_and_target_layers_are_strict():
    t = 'base_model.model.model.layers.26.self_attn.q_proj.lora_A.weight'
    assert parse_lora_key(t) == ('model.layers.26.self_attn.q_proj.weight', 'A', 26, 'q_proj')
    with pytest.raises(ValueError):
        parse_lora_key(t.replace('q_proj', 'o_proj'))
    keys = {f'model.layers.{layer}.self_attn.{projection}.weight' for layer in (26, 27)
            for projection in ('q_proj', 'v_proj')}
    assert validate_layers(keys, 28, 'last2') == [26, 27]
    with pytest.raises(ValueError):
        validate_layers(keys, 28, 'last4')


def test_only_declared_tensor_is_yielded_when_base_contains_the_stale_target():
    by_name = {'original': 'base-a', 'updated': 'patch'}
    source = {'base-a': ['original', 'updated'], 'patch': ['updated']}
    result = overlay_inventory(by_name, source)
    assert result == [('base-a', ['original']), ('patch', ['updated'])]
    with pytest.raises(ValueError):
        overlay_inventory(by_name, {'base-a': ['original', 'updated'], 'patch': []})
    with pytest.raises(ValueError):
        overlay_inventory(by_name, {'base-a': ['original', 'updated', 'unknown'], 'patch': ['updated']})
