import numpy as np
import pytest

from contrastive_runtime import boxed_open_step, boxed_trace
from math_pilot import normalized_plurality, summarize_rows


class BoxTokenizer:
    def decode(self, ids, **kwargs):
        return ''.join(['start ', 'reason ', r'Thus \bo', 'xed{', '42}', r' again \boxed{', '7}'][i]
                       for i in ids)


def test_last_box_is_bound_to_opening_token_and_predecessor():
    ids = [0, 1, 2, 3, 4, 5, 6]
    tokenizer = BoxTokenizer()
    assert boxed_open_step(tokenizer, ids, tokenizer.decode(ids)) == 2
    assert boxed_open_step(tokenizer, ids, tokenizer.decode(ids), last=True) == 5
    assert boxed_open_step(tokenizer, ids[:4], tokenizer.decode(ids[:4])) == 2
    trace = np.arange(7).reshape(7, 1)
    np.testing.assert_array_equal(boxed_trace(trace, 2, 'pre_boxed'), [2])
    np.testing.assert_array_equal(boxed_trace(trace, 2, 'reasoning_mean'), [1.5])
    assert np.isnan(boxed_trace(trace, None, 'pre_boxed')).all()
    assert np.isnan(boxed_trace(trace, 0, 'reasoning_mean')).all()


def test_grouping_coalesces_votes_and_compares_after_grouping():
    c = lambda x, y: x.lower() == y.lower()
    assert normalized_plurality(['x', 'X', '3', '3'], c) == [0, 1]
    assert normalized_plurality(['', '', ''], c) == []


def test_reporting_distinguishes_unparseable_math_from_cutoffs_and_reuses_prefixes():
    scores = [{'strict_answer': 'x', 'strict_correct': True, 'normalized_answer': 'x', 'normalized_correct': True},
              {'strict_answer': 'X', 'strict_correct': False, 'normalized_answer': 'X', 'normalized_correct': True},
              {'strict_answer': '', 'strict_correct': False, 'normalized_answer': '', 'normalized_correct': False}]
    rows = [{'q': 0, 'member': j, 'outcomes': {'1024': s | {'finish_reason': 'length' if j==2 else 'stop'},
             '2048': s | {'finish_reason': 'stop'}}} for j,s in enumerate(scores)]
    result = summarize_rows(rows, n=1, k=3, cap=1024, equivalent=lambda x,y: x.lower()==y.lower())
    assert result['official']['accuracy_pct'] == 100.
    assert result['normalized']['accuracy_pct'] == 100.
    assert result['truncation_count'] == 1
    assert result['official']['abstention_count'] == 1


def test_runtime_caches_prefix_controls_and_hides_opening_token(monkeypatch):
    import pytest

    torch = pytest.importorskip('torch')
    transformers = pytest.importorskip('transformers')
    from types import SimpleNamespace
    from contrastive_runtime import ContrastiveRuntime

    class Tokenizer:
        fragments = {2: 'Reasoning ', 3: r'ends \bo', 4: 'xed{', 5: '42}', 31: ''}

        def __call__(self, prompts, **kwargs):
            ids = torch.tensor([[1, 1] for _ in prompts])
            return SimpleNamespace(input_ids=ids, attention_mask=(ids != 0).long())

        def decode(self, ids, **kwargs):
            return ''.join(self.fragments.get(i, '') for i in ids)

    conf = transformers.Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                    num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=32)
    model = transformers.Qwen2ForCausalLM(conf).eval().requires_grad_(False)
    runtime = object.__new__(ContrastiveRuntime)
    runtime.torch, runtime.device, runtime.model = torch, torch.device('cpu'), model
    runtime.blocks, runtime.layers = model.model.layers, (0,)
    runtime.prompts, runtime.split = {'dev': ['toy']}, {'dev': [{}]}
    runtime.contract, runtime.tokenizer = {'seed': 94, 'max_tokens': 6}, Tokenizer()
    runtime.feature_dimension, runtime.eos_token_ids, runtime.pad_token_id = 16, [31], 0
    runtime.logit_options = {'logits_to_keep': 1}
    runtime._row_score = lambda *_: ('', False, 0.)
    steps = iter((2,3,4,5,31))
    monkeypatch.setattr(runtime, '_sample_next', lambda logits,*_: torch.full((len(logits),),next(steps),dtype=torch.long))
    rows, hidden = runtime.generate('dev', [(0,0)], feature_keys=['l0_pre_boxed','l0_reasoning_mean'],
                                    temperature=.6, prefix_cap=2)
    row = rows[0]
    assert row['pre_boxed_step'] == 1 and row['pre_boxed_mean_logprob'] is not None
    assert row['prefix']['finish_reason'] == 'length' and row['prefix']['boxed_marker_count'] == 0
    assert np.isnan(hidden['l0_pre_boxed_at2']).all()
    np.testing.assert_equal(hidden['l0_pre_boxed'],hidden['l0_reasoning_mean'])


def test_support_capture_rejects_unexposed_panels():
    from math_pilot import validate_manifest

    rows = [{'source_row_id': str(i), 'level': 3+(i%3), 'ground_truth': '1',
             'messages': [{'role': 'user', 'content': '1'}]} for i in range(120)]
    assert validate_manifest({'support': rows}, panel='support') == rows
    with pytest.raises(ValueError, match='support-only'):
        validate_manifest({'support': rows, 'dev': []}, panel='support')
