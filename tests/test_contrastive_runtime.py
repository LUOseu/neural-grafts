from contrastive_runtime import emission_site, per_ticket_seed, requested_features
import pytest


class ToyTokenizer:
    def decode(self, ids, **kwargs):
        mapping = {0: '<think>2+2=4', 1: '</', 2: 'think>', 3: '<answer>4', 4: '</answer>', 5: '<eos>'}
        return ''.join(mapping[i] for i in ids if i != 5)


def test_closing_marker_uses_the_logits_state_that_emitted_its_last_token():
    tokenizer = ToyTokenizer()
    ids = [0, 1, 2, 3, 4, 5]
    text = tokenizer.decode(ids)
    assert emission_site(tokenizer, ids, text, '</think>') == 2
    assert emission_site(tokenizer, ids, text, '</answer>') == 4
    assert emission_site(tokenizer, ids, text, '</missing>') is None


def test_ticket_rng_is_assignment_keyed_and_not_batch_indexed():
    assert per_ticket_seed(2861, 71, (2, 18)) == per_ticket_seed(2861, 71, (2, 18))
    seeds = {per_ticket_seed(2861, stream, (slot, question))
             for stream in (0, 1, 71) for slot in range(50) for question in range(256)}
    assert len(seeds) == 3 * 50 * 256


def test_feature_validation_binds_site_and_zero_based_layer():
    assert requested_features((14, 20), ['l20_last', 'l14_answer_end']) == {14: ('answer_end',), 20: ('last',)}
    assert requested_features((14, 20), []) == {}
    assert len(requested_features((14,))) == 1
    with pytest.raises(ValueError):
        requested_features((14, 20), ['l21_last'])


def test_cached_decode_and_residual_hooks_on_tiny_qwen(monkeypatch):
    torch = pytest.importorskip('torch')
    transformers = pytest.importorskip('transformers')
    import numpy as np
    from types import SimpleNamespace
    from contrastive_runtime import ContrastiveRuntime

    class CPUTokenizer:
        def __call__(self, prompts, **kwargs):
            input_ids = torch.tensor([([0, 0, 1, 2] if p == 'short' else [1, 2, 3, 4]) for p in prompts])
            return SimpleNamespace(input_ids=input_ids, attention_mask=(input_ids != 0).long())

        def decode(self, ids, **kwargs):
            return ''.join('x' for _ in ids)

    torch.manual_seed(7)
    config = transformers.Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                                      num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
                                      max_position_embeddings=64, use_cache=True)
    model = transformers.Qwen2ForCausalLM(config).eval()
    model.requires_grad_(False)
    runtime = object.__new__(ContrastiveRuntime)
    runtime.torch, runtime.device, runtime.model = torch, torch.device('cpu'), model
    runtime.blocks, runtime.layers = model.model.layers, (0, 1)
    runtime.prompts, runtime.split = {'test': ['short', 'long']}, {'test': [{}, {}]}
    runtime.contract, runtime.tokenizer = {'seed': 94, 'max_tokens': 4}, CPUTokenizer()
    runtime.feature_dimension, runtime.eos_token_ids, runtime.pad_token_id = 16, [31], 0
    runtime.logit_options = {'logits_to_keep': 1}
    monkeypatch.setattr('contrastive_runtime.Runtime.score', lambda *_: ('x', True, 1.0))
    handles = []
    call_masks = []

    def count(module, args, kwargs):
        call_masks.append(kwargs['attention_mask'].shape)
        assert torch.is_inference_mode_enabled()

    handles.append(model.register_forward_pre_hook(count, with_kwargs=True))
    init = [(0, 0), (0, 1)]
    rows, hidden = runtime.generate('test', init, feature_keys=['l0_mean', 'l1_last', 'l1_answer_end'])
    assert len(call_masks) == max(row['tokens'] for row in rows)
    assert call_masks[0] == (2, 4)
    assert hidden['l0_mean'].shape == (2, 16)
    assert np.isfinite(hidden['l1_last']).all() and np.isnan(hidden['l1_answer_end']).all()
    assert [r['prompt_tokens'] for r in rows] == [2, 4]
    call_masks.clear()
    _, steered = runtime.generate('test', init, steering={0: np.full(16, .5)}, feature_keys=['l1_last'])
    assert not np.allclose(steered['l1_last'], hidden['l1_last'])
    assert not any(layer._forward_hooks for layer in runtime.blocks)
    for handle in handles:
        handle.remove()
