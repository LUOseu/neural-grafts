from types import SimpleNamespace


from formal_discovery import atomic_json, read_json
from zero_shot_wts import plan, run


def test_plan_has_equal_budget_and_zero_label_selection():
    rules, perturbations = plan((.0005, .001, .002), (.3, .6), 2861)
    assert len(rules) == 29
    assert all(len(rule['tickets']) == len(set(map(tuple, rule['tickets']))) == 20 for rule in rules)
    assert {r['temperature'] for r in rules if r['name'].startswith('base')} == {.3, .6}
    assert all(perturbations[i][1] == rule['sigma'] for rule in rules if rule['sigma']
               for i, _ in rule['tickets'])
    assert all(len({i for i, _ in rule['tickets']}) == rule['experts'] for rule in rules)
    assert len({seed for seed, _ in perturbations}) == 20


def test_gpu_entry_uses_only_frozen_test_prompts_and_reuses_ballots(tmp_path, monkeypatch):
    import zero_shot_wts as runner

    split = tmp_path / 'split.json'
    atomic_json(split, {'support': ['poisoned'], 'dev': ['poisoned'], 'test': list(range(256))})
    source = tmp_path / 'source.json'
    atomic_json(source, {'max_tokens': 24, 'seed': 7})
    seen = []

    class Runtime:
        setup_s = 1

        def __init__(self, config, panels):
            assert not panels['dev'] and panels['test'] == list(range(256))
            assert panels['support'] == []
            self.split = panels

        def generate(self, panel, requests, **kwargs):
            assert panel == 'test'
            seen.extend((kwargs['temperature'], member, q) for member, q in requests)
            return [dict(q=q, member=member, answer='x', correct=True, tokens=4, prompt_tokens=2)
                    for member, q in requests]

    monkeypatch.setattr(runner, 'Runtime', Runtime)
    monkeypatch.setattr(runner, 'runtime_config', lambda *args: {'max_tokens': 24})
    args = SimpleNamespace(task='countdown', source=source, split=split, out=tmp_path/'out',
                           temperatures=[.3], sigmas=[.001], seed=7, base_reference=None, minimal=True)
    run(args)
    assert len(seen) == len(set(seen))
    assert len(seen) == 40 * 256
    before = list(seen)
    run(args)
    assert seen == before
    result = read_json(args.out/'summary.json')
    assert result['status'] == 'COMPLETE' and result['discovery_gpu_s'] == 0.
    assert all(r['accuracy_pct'] == 100. and r['exact_flips'] == 0 for r in result['results'])


def test_minimal_plan_is_two_same_budget_unchanged_original_arms():
    from blackbox_factorial import tickets_needed
    from zero_shot_wts import SIGMAS

    full, full_pool = plan(SIGMAS, (.3, .6), 75113)
    small, small_pool = plan(SIGMAS, (.3, .6), 75113, minimal=True)
    assert [arm['name'] for arm in small] == ['base_1x20_t0.3', 's0.001_5x4_t0.3']
    assert all(arm in full for arm in small)
    assert small_pool == full_pool
    assert len(tickets_needed(small)) == 40
