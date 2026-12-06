import numpy as np
import pytest

from intervention_runtime import InterventionRuntime, OutputIntervention, ProjectionDelta


def tiny_runtime():
    from types import SimpleNamespace

    torch = pytest.importorskip('torch')
    transformers = pytest.importorskip('transformers')

    class Tokenizer:
        def __call__(self, prompts, **kwargs):
            input_ids = torch.tensor([([0, 0, 1, 2] if prompt == 'short' else [1, 2, 3, 4])
                                      for prompt in prompts])
            if len(prompts) == 1 and prompts[0] == 'short':
                input_ids = input_ids[:, 2:]
            return SimpleNamespace(input_ids=input_ids, attention_mask=(input_ids != 0).long())

        def decode(self, ids, **kwargs):
            return ' '.join(map(str, ids))

    torch.manual_seed(14)
    config = transformers.Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                                      num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
                                      max_position_embeddings=64, use_cache=True)
    model = transformers.Qwen2ForCausalLM(config).eval().requires_grad_(False)
    rt = object.__new__(InterventionRuntime)
    rt.torch, rt.device, rt.model = torch, torch.device('cpu'), model
    rt.blocks, rt.layers = model.model.layers, (0, 1)
    rt.prompts, rt.split = {'support': ['short', 'long']}, {'support': [{}, {}]}
    rt.contract, rt.tokenizer = {'seed': 94, 'max_tokens': 3}, Tokenizer()
    rt.feature_dimension, rt.eos_token_ids, rt.pad_token_id = 16, [31], 0
    rt.logit_options = {'logits_to_keep': 1}
    rt._row_score = lambda *_: ('', False, 0.)
    return rt


def test_bias_validation_requires_both_factors():
    bias = np.zeros(32)
    with pytest.raises(ValueError, match='together'):
        OutputIntervention(bias, left=np.zeros((16, 8))).validate(16, 32)
    with pytest.raises(ValueError, match='bias'):
        OutputIntervention(np.zeros(31)).validate(16, 32)


def test_output_controls_modify_same_prefix_and_generation_without_sticking():
    rt = tiny_runtime()
    requests = [(0, [5, 6, 7], [0, 2, 3]), (1, [3, 2], [1, 0])]
    bias = np.zeros(32)
    bias[11] = 10.
    control = OutputIntervention(bias)
    patch = rt.matched_prefixes('support', requests, output_control=control)
    assert patch['qids'].tolist() == [0, 0, 0, 1, 1]
    assert patch['positions'].tolist() == [0, 2, 3, 1, 0]
    np.testing.assert_allclose(patch['centered_delta'], np.broadcast_to(bias - bias.mean(), (5, 32)), atol=2e-6)
    init = [(0, 0), (1, 1)]
    base, _ = rt.generate('support', init, feature_keys=[])
    patched, _ = rt.generate('support', init, output_control=control, feature_keys=[])
    assert all(row['token_ids'] == [11] * 3 for row in patched)
    again, _ = rt.generate('support', init, feature_keys=[])
    assert base == again
    assert not rt.model.get_output_embeddings()._forward_hooks


def test_ranked_output_uses_base_unembedding_input():
    rt = tiny_runtime()
    rng = np.random.default_rng(112)
    left = rng.normal(size=(16, 8)).astype(np.float32)
    right = rng.normal(size=(8, 32)).astype(np.float32)
    mean = rng.normal(size=16).astype(np.float32)
    fitted = OutputIntervention(np.ones(32), left, right, mean, scale=.4)
    patch = rt.matched_prefixes('support', [(0, [5, 6], [0, 2])], output_control=fitted)
    estimate = .4 * (np.ones(32) + ((patch['hidden'] - mean) @ left) @ right)
    np.testing.assert_allclose(patch['centered_delta'], estimate - estimate.mean(axis=-1, keepdims=True), atol=5e-6)


def test_residual_and_projection_have_paired_effect_and_restore_frozen_weights():
    rt = tiny_runtime()
    requests = [(0, [5, 6, 7], [0, 2])]
    original = {key: p.detach().clone() for key, p in rt.model.named_parameters()}
    residual = rt.matched_prefixes('support', requests, steering={0: np.full(16, .5)})
    assert np.max(np.abs(residual['centered_delta'])) > .01
    module = 'model.layers.0.self_attn.v_proj'
    rng = np.random.default_rng(15)
    delta = ProjectionDelta(rng.normal(size=(8, 16)), rng.normal(size=(16, 8)), scale=.05)
    lowrank = rt.matched_prefixes('support', requests, lowrank={module: delta})
    assert np.max(np.abs(lowrank['centered_delta'])) > .01
    np.testing.assert_array_equal(lowrank['base_logits'], residual['base_logits'])
    assert all(rt.torch.equal(p, original[key]) for key, p in rt.model.named_parameters())
    assert not any(module._forward_hooks for module in rt.model.modules())
    np.testing.assert_array_equal(rt.matched_prefixes('support', requests)['centered_delta'], 0)


def test_per_ticket_pool_limit_holds_with_cached_batch():
    rt = tiny_runtime()
    bias = np.zeros(32)
    bias[11] = 10.
    rows, _ = rt.generate('support', [(0, 0), (1, 1)], output_control=OutputIntervention(bias),
                          ticket_caps=[1, 3], feature_keys=[])
    assert [row['token_ids'] for row in rows] == [[11], [11, 11, 11]]
    assert sum(row['tokens'] for row in rows) == 4
    assert [row['finish_reason'] for row in rows] == ['length', 'length']


def test_paired_teacher_forcing_matches_cached_prefixes_for_residual_action():
    rt = tiny_runtime()
    tokens = [5, 6, 7]
    seen = []

    def force_next(logits, _temperature, _uniforms):
        seen.append(logits[0].clone().numpy())
        return rt.torch.tensor([tokens[len(seen) - 1]])

    direction = {0: np.linspace(-.4, .4, 16)}
    rt._sample_next = force_next
    rows, _ = rt.generate('support', [(0, 0)], steering=direction, feature_keys=[])
    assert rows[0]['token_ids'] == tokens
    teacher = rt.matched_prefixes('support', [(0, tokens, [0, 1, 2])], steering=direction)
    np.testing.assert_allclose(teacher['treatment_logits'], np.array(seen), atol=1e-6, rtol=1e-5)
