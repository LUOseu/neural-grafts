import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from formal_serving import Arm
import formal_lora_serving as serving
from formal_lora_serving import build_arms, compare_schedules, evaluate_mixed
from formal_discovery import atomic_json, read_json


class Runtime:
    split = {'test': [None, None]}

    def __init__(self, bad_route=False):
        self.waves = []
        self.bad_route = bad_route

    def generate_mixed(self, split, requests, temperature, stream):
        self.waves.append(tuple(requests))
        rows = []
        for slot, q, candidate in requests:
            answer = ('a', 'a', 'b')[slot] if q == 0 else ('', 'b', 'a')[slot]
            rows.append({'member': (5 if self.bad_route else slot), 'q': q, 'answer': answer, 'correct': answer == 'a',
                         'tokens': 3, 'prompt_tokens': 2, 'perturbation': candidate})
        return rows


def test_exact_audit_fills_only_missing_wave_ballots():
    r = Runtime()
    arm = Arm('weighted_mixed', ((1, .01), (2, .01), (3, .01)), (3, 2, 1), (0, 1, 2), 0., 2)
    data = evaluate_mixed(r, 'test', arm, ingress=2, stream=2)
    assert [q['answer'] for q in data['questions']] == ['a', 'b']
    assert [q['calls'] for q in data['questions']] == [2, 2]
    assert data['generated_tokens'] == 12
    assert data['vote_identity']['skipped_calls_filled'] == 2
    assert data['vote_identity']['audit_generated_tokens'] == 6
    assert data['vote_identity']['flips'] == 0
    assert r.waves == [((0, 0, (1, .01)), (0, 1, (1, .01)), (1, 0, (2, .01)), (1, 1, (2, .01))),
                       ((2, 0, (3, .01)), (2, 1, (3, .01)))]


def test_mixed_evaluator_rejects_wrong_route_and_noninteger_weights():
    arm = Arm('mixed', ((1, .01), (2, .01), (3, .01)), (3, 2, 1), (0, 1, 2), 0., 2)
    with pytest.raises(ValueError, match='ballot IDs'):
        evaluate_mixed(Runtime(bad_route=True), 'test', arm, 2, 2)
    invalid = Arm('mixed', arm.voters, (3., 2, 1), arm.priority, 0., 2)
    with pytest.raises(ValueError, match='positive integer'):
        evaluate_mixed(Runtime(), 'test', invalid, 2, 2)


def test_sched_comparison_keeps_nominal_roster_and_reports_shift():
    arm = Arm('x', ((1, .01), (2, .01), (3, .01)), (3, 2, 1), (0, 1, 2), 0., 2, (10, 20, 30))
    first = evaluate_mixed(Runtime(), 'test', arm, 2, 2)
    mix = evaluate_mixed(Runtime(), 'test', arm, 2, 2)
    mix['decoded_rows'][0]['answer'] = 'c'
    report = compare_schedules(first, mix)
    assert report['full_ballot_answer_disagreements'] == 1
    assert report['full_ballot_count'] == 6
    assert report['online_answer_disagreements'] == 0
    mix['voter_ids'] = [20, 10, 30]
    with pytest.raises(ValueError, match='same frozen roster'):
        compare_schedules(first, mix)


def test_serving_arms_share_discovery_rosters_weight_and_tie_priority():
    candidates = [{'id': i, 'seed': i + 20, 'sigma': .001, 'correct': [i % 2 == 0, i % 3 == 0]} for i in range(20)]
    discovery = {'primary': {'candidates': candidates}, 'random_pool': {'candidates': candidates}}
    calibration = {k: {'selected_temperature': .6} for k in (10, 50)}
    arms = build_arms(discovery, calibration, 4, 2)
    assert len(arms) == 11
    for name in ('top10_uniform_exact', 'tandem10_uniform_exact', 'tandem10_softmax_exact'):
        serial = arms[name]
        mixed = arms[name + '_mixed']
        assert (serial.voters, serial.weights, serial.priority) == (mixed.voters, mixed.weights, mixed.priority)
        assert serial.block == 1 and mixed.block == 2


def test_full_mock_pipeline_keeps_ballot_ledger_and_contrasts(tmp_path, monkeypatch):
    class MockRuntime:
        setup_s = 1.

        def __init__(self, contract, split):
            self.split = split

        def memory_snapshot(self):
            return {'device_used_mib': 20000}

        def generate(self, split, assignments, temperature=0, perturbation=None, stream=0):
            return self.generate_mixed(split, [(slot, q, perturbation) for slot, q in assignments], temperature, stream)

        def generate_mixed(self, split, requests, temperature=0, stream=0):
            return [{'member': slot, 'q': q, 'answer': 'a' if (q % 2 == 0 or slot < 8) else 'b',
                     'correct': q % 2 == 0 or slot < 8, 'tokens': 3, 'prompt_tokens': 5}
                    for slot, q, _ in requests]

    class MockMonitor:
        def __init__(self, *_):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def report(self, *_):
            return {'peak_online_device_memory_mib_sampled': 20300}

    monkeypatch.setitem(sys.modules, 'formal_lora_runtime', SimpleNamespace(LoRARuntime=MockRuntime))
    monkeypatch.setattr(serving, 'MemoryMonitor', MockMonitor)
    candidates = [{'id': i, 'seed': i, 'sigma': .001, 'correct': [i % 2 == 0, i % 3 == 0]} for i in range(20)]
    group = {'candidates': candidates, 'allocated_gpu_s': 120, 'generated_tokens': 200}
    atomic_json(tmp_path / 'discovery.json', {'primary': group, 'random_pool': group})
    atomic_json(tmp_path / 'contract.json', {'max_loras': 4})
    atomic_json(tmp_path / 'split.json', {'dev': list(range(4)), 'test': list(range(8))})
    args = SimpleNamespace(run_dir=tmp_path, mixed_width=2, gpu_util=None, ingress_batch=4, base_exact_chunk=4,
                           temperatures=[.6], memory_gpu='0', memory_poll_s=.5, margin_pp=1., arms=[])
    serving.run(args)
    summary = read_json(tmp_path / 'serving' / 'summary.json')
    assert len(summary['completed_arms']) == 11 and not summary['missing_arms']
    assert all(arm['audit_flips'] in (0, None) for arm in summary['per_arm'].values())
    assert set(summary['serial_vs_mixed']) == set(serving.MIXED_ROSTERS)
    assert summary['per_arm']['tandem10_softmax_exact_mixed']['memory']['peak_online_device_memory_mib_sampled'] == 20300
    assert summary['point_estimate_frontiers']['1000']['nondominated']


def test_asymmetric_wave_plan_preserves_exactness_and_records_first_wave():
    runtime = Runtime()
    arm = Arm('asymmetric', ((1, .01), (2, .01), (3, .01)), (3, 2, 1), (0, 1, 2), 0., 2)
    result = evaluate_mixed(runtime, 'test', arm, 2, 2, wave_sizes=(2, 1))
    assert result['wave_sizes'] == [2, 1] and result['first_wave_stop_count'] == 2
    assert result['vote_identity']['flips'] == 0
    with pytest.raises(ValueError, match='partition'):
        evaluate_mixed(Runtime(), 'test', arm, 2, 2, wave_sizes=(3,))


def test_adaptive_tail_bound_and_routing():
    from collections import Counter
    from formal_lora_serving import first_certifiable_prefix

    assert first_certifiable_prefix(Counter(a=2, b=1), [1, 1, 1, 1]) == 2
    assert first_certifiable_prefix(Counter(a=3, b=1), [1, 1, 1]) == 1
    runtime = Runtime()
    arm = Arm('adaptive', ((1, .01), (2, .01), (3, .01)), (1, 1, 1), (0, 1, 2), 0., 2)
    row = evaluate_mixed(runtime, 'test', arm, 2, 2, wave_sizes=(1, 2), adaptive_tail=True)
    assert row['vote_identity']['flips'] == 0
    assert [q['calls'] for q in row['questions']] == [2, 3]
