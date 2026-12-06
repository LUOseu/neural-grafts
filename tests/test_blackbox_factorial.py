import numpy as np

from blackbox_factorial import policies, replay, rng_slot, shard_groups, tickets_needed


def test_full_grid_and_nested_random_roster():
    panel = np.random.default_rng(7).random((48, 120)) > .5
    rules = policies(panel, .3)
    assert len(rules) == 19
    assert {row['experts'] for row in rules if row['group'] == 'tandem' and row['temperature'] == .3} == {2, 4, 5, 10, 20}
    assert all(len(row['tickets']) == 20 and len({tuple(t) for t in row['tickets']}) == 20 for row in rules)
    random = [r for r in rules if r['group'] == 'random' and r['temperature'] == .3]
    assert {i for i, _ in random[0]['tickets']} < {i for i, _ in random[-1]['tickets']}
    assert len(tickets_needed(rules)) < len(rules) * 20


def test_replay_gives_loss_decomposition_and_exact_certification():
    policy = {'temperature': .3, 'tickets': [[0, 0], [1, 0], [2, 0]]}
    keys = tickets_needed([policy])
    columns = (('x', 'a', ''), ('y', 'a', ''), ('y', 'b', ''))
    cache = {key: [{'q': q, 'answer': answer, 'correct': correct, 'tokens': 3}
                   for q, (answer, correct) in enumerate(zip(column, flags))]
             for key, column, flags in zip(sorted(keys), columns,
                                           ((True, True, False), (False, True, False), (False, False, False)))}
    result = replay(policy, cache, 3)
    assert result['winner_correct'] == [False, True, False]
    assert result['oracle_coverage'] == [True, True, False]
    assert result['exact_flips'] == 0
    assert result['full_generated_tokens'] == 27


def test_shards_partition_candidate_groups_without_duplicate_switches():
    groups = {(i, .3): list(range(i + 1)) for i in range(6)}
    left, right = (set(shard_groups(groups, 2, rank)) for rank in range(2))
    assert not left & right and left | right == groups.keys()
    assert abs(sum(len(groups[k]) for k in left) - sum(len(groups[k]) for k in right)) <= 1


def test_draw_seed_slots_are_unique_across_experts_and_reused_across_policies():
    slots = [rng_slot(candidate, draw) for candidate in [-1, *range(48)] for draw in range(20)]
    assert len(slots) == len(set(slots))
    assert slots[:20] == list(range(20))


def test_frozen_source_runs_dev_and_test_with_reusable_raw_receipts(tmp_path, monkeypatch):
    import blackbox_factorial as runner
    from formal_discovery import atomic_json, digest, read_json

    class SyntheticRuntime:
        setup_s = 0

        def __init__(self, contract, split):
            self.split = split
            assert contract['retain_raw_ballots']

        def generate(self, panel, assignments, **kwargs):
            return [{'member': member, 'q': q, 'answer': 'a', 'correct': True, 'tokens': 1,
                     'token_ids': [4], 'text': 'a', 'finish_reason': 'stop'} for member, q in assignments]

    source = tmp_path / 'source'
    out = tmp_path / 'out'
    split = {name: list(range(n)) for name, n in (('support', 120), ('dev', 64), ('test', 256))}
    atomic_json(source / 'split.json', split)
    atomic_json(source / 'contract.json', {})
    atomic_json(source / 'serving/settings.json', {'split_sha256': digest(source / 'split.json'), 'gpu_util': .58,
                                                     'max_num_seqs': 96, 'max_num_batched_tokens': 8192})
    atomic_json(source / 'serving/calibration.json', {'50': {'selected_temperature': .3}})
    atomic_json(source / 'serving/base_k50_batched.json', {'questions': [{'q': q, 'correct': True,
                                                                          'full_answer_coverage': True} for q in range(256)]})
    atomic_json(source / 'discovery.json', {'primary': {'candidates': [{'seed': i, 'sigma': .001, 'correct': [True] * 120}
                                                                      for i in range(48)]}})
    monkeypatch.setattr(runner, 'Runtime', SyntheticRuntime)
    runner.run(source, out, 1, 0, 'tandem_2x10')
    summary = read_json(out / 'summary.json')
    assert summary['primary_interior'] == 'tandem_2x10'
    assert len(summary['results']) == 19
    assert all(r['exact_flips'] == 0 for r in summary['results'])
    assert not summary['interior_point_estimates_all_positive']
    assert 'token_ids' in read_json(next((out / 'test').glob('*.json')))['rows'][0]
    assert read_json(out / 'status.json')['state'] == 'COMPLETE'


def test_unmerged_runtime_uses_formal_lora_engine_settings(monkeypatch):
    import blackbox_factorial as runner
    import bks_blackbox_probe

    monkeypatch.setattr(bks_blackbox_probe, 'RawLoRARuntime', lambda config, split: (config, split))
    contract = {'backend': 'vllm_multilora_unmerged', 'gpu_util': .8, 'rank': 8}
    config, split = runner.build_runtime(contract, {'gpu_util': None}, {})
    assert split == {} and config == contract and config['gpu_util'] == .8
    config, _ = runner.build_runtime(contract, {'gpu_util': .75}, {})
    assert config['rank'] == 8 and config['gpu_util'] == .75


def test_endpoint_labels_separate_sampled_single_draw_experts_from_pure_weight():
    from blackbox_factorial import weight_endpoints

    cells = [{'name': 'tandem_20x1', 'temperature': .3, 'experts': 20, 'accuracy_pct': 70},
             {'name': 'tandem_20x1_greedy', 'temperature': 0, 'experts': 20, 'accuracy_pct': 64},
             {'name': 'top_20x1_greedy', 'temperature': 0, 'experts': 20, 'accuracy_pct': 60},
             {'name': 'tandem_5x4', 'temperature': .3, 'experts': 5, 'accuracy_pct': 72}]
    pure, strongest = weight_endpoints(cells)
    assert pure['name'] == 'tandem_20x1_greedy'
    assert strongest['name'] == 'tandem_20x1'
