import json

from dual_axis_tandem import grid, replay, stable_slot, weights_from_support
from lora_concurrency_sprint import measure


def test_grid_has_stable_tickets_and_weight_mass():
    pool = [{'correct': [(i + q) % 5 > 1 for q in range(12)]} for i in range(48)]
    policies = list(grid(pool))
    assert len(policies) == 66
    assert {p['temperature'] for p in policies if p['experts'] == 16} == {0., .3, .5, .7}
    for policy in policies:
        k = policy['experts'] * policy['repeats']
        assert len({stable_slot(t) for t in policy['tickets']}) == k == len(policy['weights'])
        assert sorted(policy['priority']) == list(range(k))
        assert sum(policy['weights']) == 1_000_000
        assert min(policy['weights']) > 0
        json.dumps(policy)
    assert max(weights_from_support([0., 1.], 'mild')) < max(weights_from_support([0., 1.], 'softmax'))


def test_weighting_changes_aggregation_without_changing_coverage():
    def row(answer):
        return {'answer': answer, 'correct': answer == 'good', 'tokens': 100}

    cache = {((i, 0), .5): [row(answer)] for i, answer in enumerate(('bad', 'good', 'good'))}
    p = {'weights': [1, 1, 1], 'priority': [0, 1, 2], 'tickets': [(0, 0), (1, 0), (2, 0)], 'temperature': .5}
    uniform = replay(p, cache, [2, 1])
    heavy = replay(p | {'weights': [5, 1, 1]}, cache, [2, 1])
    assert uniform['coverage_pct'] == heavy['coverage_pct'] == 100
    assert uniform['accuracy_pct'] == 100 and heavy['accuracy_pct'] == 0
    assert uniform['exact_flips'] == heavy['exact_flips'] == 0
    assert heavy['first_wave_stop_pct'] == 100


def test_benchmark_dispatch_width_preserves_ticket_count(monkeypatch):
    class Monitor:
        def __init__(self, gpu, interval):
            assert gpu == 'test' and interval > 0

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def report(self, *_):
            return {}

    class Engine:
        def generate_mixed(self, _panel, tickets, **_):
            return [{'member': i, 'q': q, 'tokens': 2, 'prompt_tokens': 4} for i, q, _ in tickets]

    monkeypatch.setattr('lora_concurrency_sprint.MemoryMonitor', Monitor)
    result = measure(Engine(), 'support', [0, 1, 2, 3, 4], range(4), 2, 16, 0, 'test')
    assert result['dispatch_sizes'] == [8, 8, 4]
    assert result['requests'] == 20 and result['generated_tokens'] == 40


def test_high_n_gate_uses_matched_full_cap_gpu_seconds():
    from high_n_sprint_gate import decision

    arms = {}
    for rep in range(2):
        info = {'max_tokens': 1024, 'requests': 256, 'repetition': rep, 'generated_tokens': 150000}
        arms[f'discovery16x16_w2_r{rep}'] = info | {'width': 2, 'allocated_one_gpu_s': 360., 'generated_tokens_per_gpu_s': 416.7}
        arms[f'discovery16x16_w8_r{rep}'] = info | {'width': 8, 'allocated_one_gpu_s': 120., 'generated_tokens_per_gpu_s': 1250.}
    assert decision({'arms': arms})['gate_passed']
    arms['discovery16x16_w8_r0']['generated_tokens'] = 50000
    assert not decision({'arms': arms})['gate_passed']
