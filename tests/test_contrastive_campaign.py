import numpy as np

from contrastive_campaign import frozen_assignments, feature_values


def test_locked_prefixes_share_seeded_trajectory_ids():
    small = frozen_assignments(3, range(20))
    large = frozen_assignments(3, range(50))
    assert small == large[:60]
    assert len(large) == len(set(large))


def test_missing_tag_falls_back_to_same_trajectory_and_retains_presence():
    rows = [{'tokens': 4, 'mean_logprob': -.5}, {'tokens': 9, 'mean_logprob': -1.}]
    features = {'l14_think_end': np.array([[3., 5.], [np.nan, np.nan]]),
                'l14_last': np.array([[0., 0.], [2., 4.]])}
    observed = feature_values('l14_think_end', rows, features)
    np.testing.assert_equal(observed, [[3., 5., 1.], [2., 4., 0.]])
    assert feature_values('length_logprob', rows, features).shape == (2, 2)


def test_public_target_verifier_stops_at_first_valid_answer():
    from contrastive_campaign import prompt_verifier

    rows = [{'answer': '1', 'correct': False, 'tokens': 2},
            {'answer': '8', 'correct': True, 'tokens': 3},
            {'answer': '4', 'correct': True, 'tokens': 7},
            {'answer': '', 'correct': False, 'tokens': 5}]
    result = prompt_verifier(rows, [{'target': 4}, {'target': 8}])
    assert result['accuracy_pct'] == 100. and result['aggregation_loss_pp'] == 0.
    assert result['mean_calls'] == 1.5 and result['replay_generated_tokens'] == 12


def test_campaign_fits_dev_only_and_reuses_locked_k20_prefix(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import contrastive_campaign as campaign
    import contrastive_runtime
    from formal_discovery import atomic_json, read_json

    split = tmp_path / 'split.json'
    checkout, model, out = (tmp_path / p for p in ('judge', 'model', 'out'))
    (checkout/'data_handlers').mkdir(parents=True)
    model.mkdir()
    (model/'config.json').write_text('{}')
    (checkout/'data_handlers/gsm8k.py').write_text('# fixture')
    atomic_json(split, {panel: [{}] * count for panel, count in (('support',120), ('dev',64), ('test',256))})
    seen = []

    class Fixture:
        def __init__(self, config, split, layers):
            self.split = split
            self.layers = layers

        def generate(self, panel, assignments, **kwargs):
            seen.extend((panel, kwargs['stream'], slot, q) for slot, q in assignments)
            correct = np.asarray([(slot+q)%2==0 for slot,q in assignments])
            rows = [{'member': m,'q': q,'answer': 'c' if flag else 'w','correct': bool(flag),
                     'tokens': 4, 'mean_logprob': -.5, 'self_certainty': float(flag)}
                    for (m,q),flag in zip(assignments,correct)]
            variation = np.asarray([((m + 3*q) % 11) / 50 for m, q in assignments])
            features = {f'l{layer}_{site}': np.column_stack([correct + variation, ~correct - variation]).astype(np.float32)
                        for layer in self.layers for site in campaign.SITE_SUFFIXES}
            return rows, features

    monkeypatch.setattr(contrastive_runtime, 'ContrastiveRuntime', Fixture)
    monkeypatch.setattr(campaign, 'steering_search', lambda *args, **kwargs: {'status':'COMPLETE'})
    args = SimpleNamespace(model=str(model), checkout=checkout, out=out, split=split,
        task='gsm8k', seed=8, batch=1280, max_tokens=1024, references=None)
    args.stop_after_k20 = True
    campaign.run(args)
    assert len(seen) == len(set(seen)) == 120*8 + 64*20 + 256*20
    assert read_json(out/'spectral_summary.json')['status'] == 'K20_COMPLETE'
    args.stop_after_k20 = False
    campaign.run(args)
    assert len(seen) == len(set(seen)) == 120*8 + 64*20 + 256*50
    result = read_json(out/'spectral_summary.json')
    assert result['status'] == 'COMPLETE'
    assert result['test_arms']['20']['hidden']['accuracy_pct'] == 100.
    assert result['test_arms']['20']['hidden']['zero_flips'] == 0
    campaign.run(args)
    assert len(seen) == 120*8 + 64*20 + 256*50
