import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lowrank_center_migration import composition_tensors, normalized_terms, repeated_arm
from formal_serving import Arm
from speclr_smoke import draw_spec


def test_composition_preserves_the_sum_at_rank_sixteen():
    terms = ((102, .001), (103, .002))
    name, shape = 'layer.q_proj', (19, 21)
    down, up = composition_tensors(name, shape, terms, 'gaussian')
    individual = [draw_spec(name, shape, 8, 'gaussian', seed, rms).peft_tensors(1) for seed, rms in terms]
    assert down.shape == (16, 21)
    assert up.shape == (19, 16)
    combined = np.einsum("ik,kj->ij", up, down)
    separate = sum(np.einsum("ik,kj->ij", b, a) for a, b in individual)
    np.testing.assert_allclose(combined, separate, rtol=1e-5, atol=1e-9)


def test_migration_reuses_nested_rank8_committee_and_doubles_mass_symmetrically():
    expert = Arm('k10', ((1, .001), (2, .002)), (3, 2), (1, 0), 0., 1, (11, 12))
    arm = repeated_arm(expert, .3)
    assert arm.voters == ((1, .001), (1, .001), (2, .002), (2, .002))
    assert arm.weights == (3, 3, 2, 2)
    assert arm.priority == (2, 3, 0, 1)
    assert arm.temperature == .3
    assert normalized_terms(((9, .001), (7, .002))) == ((9, .001), (7, .002))


def test_third_wave_budget_and_temperature_only_single_draw():
    from lowrank_center_migration import scheduled_waves, sampled_arm

    assert scheduled_waves(32, 32, 16) == (32, 32, 16)
    assert scheduled_waves(32, 32, 0) == (32, 32)
    arm = Arm('k10', ((1, .001), (2, .002)), (3, 2), (1, 0), 0., 1, (11, 12))
    warm = sampled_arm(arm, .3)
    assert warm.voters == arm.voters and warm.weights == arm.weights and warm.priority == arm.priority
    assert warm.voter_ids == arm.voter_ids and warm.temperature == .3
    assert len(normalized_terms(((9, .001), (7, .002), (5, .003)))) == 3


def test_real_branch_orchestration_on_synthetic_ballots(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    import bks_multibranch_migration as runner
    from formal_discovery import atomic_json, digest, read_json

    src, out, archive = (tmp_path / key for key in ('source', 'out', 'archive'))
    model, checkout = tmp_path / 'model', tmp_path / 'judge'
    (checkout / 'data_handlers').mkdir(parents=True)
    model.mkdir()
    (model / 'config.json').write_text('{}')
    handler = checkout / 'data_handlers/countdown.py'
    handler.write_text('# Checkpoint fixture\n')
    split = {panel: [{'numbers': [1, 2], 'target': q} for q in ids]
             for panel, ids in (('support', range(1, 3)), ('dev', range(10, 15)), ('test', range(20, 25)))}
    atomic_json(src / 'split.json', split)
    atomic_json(src / 'contract.json', {'rank': 8, 'task': 'countdown', 'max_tokens': 16,
        'model': str(model), 'official_checkout': str(checkout), 'model_config_sha256': digest(model / 'config.json'),
        'handler_sha256': digest(handler), 'max_loras': 2, 'discovery_width': 2})
    atomic_json(archive / 'base_redraw_novel_rescue.json', {})
    baseline = [{'q': i, 'correct': False} for i in range(5)]

    class FixtureRuntime:
        def __init__(self, contract, split):
            self.contract, self.split = contract, split

        def generate_mixed(self, panel, requests, **kwargs):
            return [{'q': q, 'member': slot, 'answer': 'ok' if q < len(terms) else 'wrong',
                     'correct': q < len(terms), 'tokens': 2, 'reward': float(q < len(terms)), 'prompt_tokens': 4}
                    for slot, q, terms in requests]

        def generate_model(self, panel, terms, assignments):
            return self.generate_mixed(panel, [(slot, q, terms) for slot, q in assignments])

        def generate(self, panel, assignments, temperature, perturbation, stream):
            return self.generate_mixed(panel, [(slot, q, perturbation) for slot, q in assignments])

        def verify_base(self):
            return {'base_token_ids_identical': True}

    monkeypatch.setattr(runner, 'MigrationRuntime', FixtureRuntime)
    monkeypatch.setattr(runner, 'refs', lambda *args: (baseline, set(range(5)), 'synthetic',
        {'prefix': {'50': {'winner_novel_rescue_qids': []}}}))
    import time
    monkeypatch.setattr(runner, 'wait_json', lambda path: (
        time.sleep(.005) or read_json(path)) if path.is_file() else wait_fast(path))

    def wait_fast(path):
        for _ in range(400):
            if path.is_file():
                return read_json(path)
            time.sleep(.005)
        raise TimeoutError(path)

    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = [pool.submit(runner.run, SimpleNamespace(source=src, out=out, archive=archive, seed=7351,
                  wave1=10, wave2=10, wave3=2, branch=name)) for name in ('static', 'adaptive')]
        for task in tasks:
            task.result()
    result = read_json(out / 'summary.json')
    assert read_json(out/'adaptive_wave3_trigger.json')['run']
    assert set(result['adaptive_minus_static']) == {'2', '3'}
    for wave, pairs in (('2', 55), ('3', 64)):
        for name in ('adaptive','static'):
            cell = result['branches'][name]['waves'][wave]
            assert cell['offline']['pairs'] == pairs
            assert cell['serving']['20']['warm']['zero_flips'] == 0
