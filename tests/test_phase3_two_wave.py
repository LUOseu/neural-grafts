from pathlib import Path
import json
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import phase3_two_wave as wave
from formal_discovery import candidates
from phase3_two_wave import DenseWaveRuntime, TrialConfig, run_trial


SPLIT = {name: [{'numbers': [1, 2, 3], 'target': j * 10 + i} for i in range(4)]
         for j, name in enumerate(('support', 'dev', 'test'))}


class FakeRuntime:
    def __init__(self, reject=False, fail_after=None, out=None):
        self.calls = []
        self.reject = reject
        self.fail_after = fail_after
        self.out = out

    def generate_model(self, split, terms, assignments, *, stream=0):
        if len(self.calls) == self.fail_after:
            raise RuntimeError('simulated interruption')
        self.calls.append((split, terms))
        if split == 'dev':
            score = 2 if self.reject else 1 + len(terms)
        elif split == 'test':
            if self.out is not None:
                assert (self.out / 'frozen_selection.json').is_file()
                assert all((self.out / 'pools' / f'{arm}.json').is_file() for arm in ('static', 'adaptive'))
            score = 4 - len(terms)
        else:
            score = 4
        return [{'q': q, 'member': member, 'answer': str(q if q < score else -1), 'correct': q < score,
                 'reward': int(q < score),
                 'tokens': 2 + len(terms), 'prompt_tokens': 5} for member, q in assignments]


def config():
    return TrialConfig(seed=27, wave1=6, wave2=6, max_tokens=8)


def test_equal_budget_and_gate_monotonicity_does_not_imply_test_monotonicity(tmp_path):
    fake = FakeRuntime(out=tmp_path)
    data = run_trial(fake, SPLIT, config(), tmp_path)
    first_test = next(i for i, (panel, _) in enumerate(fake.calls) if panel == 'test')
    assert all(panel == 'test' for panel, _ in fake.calls[first_test:])
    static, adaptive = data['arms']['static'], data['arms']['adaptive']
    assert static['offline']['pairs'] == adaptive['offline']['pairs'] == 60
    assert static['offline']['generated_token_ceiling'] == adaptive['offline']['generated_token_ceiling'] == 480
    assert static['offline']['gate_pairs'] == adaptive['offline']['gate_pairs'] == 12
    assert static['offline']['generated_tokens'] != adaptive['offline']['generated_tokens']
    assert adaptive['gate_accuracy_history'] == [.25, .5, .75]
    assert static['gate_accuracy_history'] == [.25, .5, .5]
    assert adaptive['terminal_test']['accuracy'] == .5
    assert static['terminal_test']['accuracy'] == .75
    assert data['test_adaptive_minus_static']['delta_pp'] == -25
    assert data['physical']['offline_pairs'] == 92


def test_complete_unions_single_wave_rank_two_and_exact_audit(tmp_path):
    result = run_trial(FakeRuntime(out=tmp_path), SPLIT, config(), tmp_path)
    assert result['schema_version'] == 2 and result['evidence_kind'] == 'mock'
    frozen = json.loads((tmp_path / 'frozen_selection.json').read_text())
    for arm in ('static', 'adaptive'):
        pool = json.loads((tmp_path / 'pools' / f'{arm}.json').read_text())['candidates']
        assert [row['id'] for row in pool] == list(range(12))
        assert all(len(row['correct']) == 4 for row in pool)
        assert sum(len(row['terms']) == 2 for row in pool) == (6 if arm == 'adaptive' else 0)
        serving = result['arms'][arm]['tandem10_exact']
        assert serving['k'] == 10 and serving['ballot_block'] == 1
        assert all(weight > 0 and isinstance(weight, int) for weight in serving['weight_mass'])
        assert serving['voter_ids'] == frozen[arm]['tandem10']['voter_ids']
        assert serving['fixed_tie_priority'] == frozen[arm]['tandem10']['fixed_tie_priority']
        answer_log = json.loads((tmp_path / serving['record']).read_text())
        audit = answer_log['vote_identity']
        assert audit['checked'] and audit['flips'] == 0 and audit['skipped_calls_filled'] > 0
        tickets = [(row['q'], row['member']) for row in answer_log['decoded_rows'] + audit['audit_rows']]
        assert len(tickets) == len(set(tickets)) == 40
        assert result['physical']['tandem10_online']['generated_tokens'] > 0
        assert result['physical']['tandem10_audit']['generated_tokens'] > 0
    assert [Path(g['challenger_record']).name for g in result['arms']['static']['gates']] == [
        'static_gate_rank1', 'static_gate_rank2']
    ranked = json.loads((tmp_path / 'pools/static.json').read_text())['candidates']
    for i in (1, 2):
        challenge = json.loads((tmp_path / 'records' / f'static_gate_rank{i}.json').read_text())
        assert challenge['terms'] == ranked[i - 1]['terms']


def test_both_tandem_rosters_can_pick_the_last_wave2_candidate(tmp_path):
    good = candidates(12, config().seed)[-1]['seed']

    class StrongTail(FakeRuntime):
        def generate_model(self, split, terms, assignments, *, stream=0):
            rows = super().generate_model(split, terms, assignments, stream=stream)
            if split == 'support':
                for row in rows:
                    row.update(correct=terms[-1][0] == good, reward=int(terms[-1][0] == good))
            return rows

    result = run_trial(StrongTail(), SPLIT, config(), tmp_path)
    for arm in result['arms'].values():
        vote = arm['tandem10_exact']
        assert vote['voter_ids'][0] == 11
        assert vote['weight_mass'][0] > vote['weight_mass'][-1] > 0


def test_failed_certificate_is_preserved_and_never_marked_complete(tmp_path, monkeypatch):
    original_serve = wave.serve

    def corrupt(*args, **kwargs):
        result = original_serve(*args, **kwargs)
        result['vote_identity']['flips'] = 1
        return result

    monkeypatch.setattr(wave, 'serve', corrupt)
    with pytest.raises(RuntimeError, match='nonzero-flip audit'):
        run_trial(FakeRuntime(), SPLIT, config(), tmp_path)
    assert not (tmp_path / 'summary.json').exists()
    audited = json.loads((tmp_path / 'serving/static_tandem10_exact.json').read_text())
    assert audited['vote_identity']['flips'] == 1


def test_rejected_challengers_retain_base_and_are_still_charged(tmp_path):
    fake = FakeRuntime(reject=True)
    result = run_trial(fake, SPLIT, config(), tmp_path)
    assert all(not arm['terminal_terms'] for arm in result['arms'].values())
    assert all(arm['offline']['pairs'] == 60 for arm in result['arms'].values())
    assert all(arm['pool_size'] == 12 for arm in result['arms'].values())
    assert all(not gate['accepted'] for arm in result['arms'].values() for gate in arm['gates'])


def test_candidate_checkpoints_are_reused_and_contract_cannot_change(tmp_path):
    interrupted = FakeRuntime(fail_after=5)
    with pytest.raises(RuntimeError, match='simulated interruption'):
        run_trial(interrupted, SPLIT, config(), tmp_path)
    resumed = FakeRuntime()
    result = run_trial(resumed, SPLIT, config(), tmp_path)
    assert len(interrupted.calls) + len(resumed.calls) == 45
    assert result['arms']['adaptive']['offline']['pairs'] == 60
    (tmp_path / 'progress.json').unlink()
    complete = FakeRuntime()
    assert run_trial(complete, SPLIT, config(), tmp_path) == result
    assert not complete.calls
    assert json.loads((tmp_path / 'progress.json').read_text())['status'] == 'COMPLETE'
    with pytest.raises(ValueError, match='contract'):
        run_trial(resumed, SPLIT, TrialConfig(seed=28, wave1=6, wave2=6, max_tokens=8), tmp_path)


def test_split_overlap_fails_before_generation(tmp_path):
    duplicate = {k: list(v) for k, v in SPLIT.items()}
    duplicate['test'][0] = duplicate['support'][0]
    fake = FakeRuntime()
    with pytest.raises(ValueError, match='overlapping'):
        run_trial(fake, duplicate, config(), tmp_path)
    assert not fake.calls


def test_optional_paired_gate_rejects_positive_but_uncertain_gain(tmp_path):
    result = run_trial(FakeRuntime(), SPLIT, TrialConfig(27, 6, 6, 8, gate_alpha=.05), tmp_path)
    for arm in result['arms'].values():
        assert not arm['terminal_terms']
        assert arm['gates'][0]['delta_pp'] == 25
        assert arm['gates'][0]['paired_exact_one_sided_p'] == .5
        assert arm['offline']['gate_pairs'] == 12


def test_original_snapshot_restored_after_failed_second_wave_decode():
    commands = []

    class Backend:
        snapshot = {'n_tensors': 4}

        def rpc(self, *args):
            commands.append(args)
            return {'restored': 4}

        def generate(self, *args, **kwargs):
            raise RuntimeError('decode failed')

    with pytest.raises(RuntimeError, match='decode failed'):
        DenseWaveRuntime(Backend()).generate_model('support', ((101, .001), (204, .002)), [(0, 0)])
    assert commands == [('perturb_self_weights', 101, .001, False),
                        ('perturb_self_weights', 204, .002, False), ('ts_restore_base',)]


def test_formal_split_per_arm_and_physical_costs(tmp_path):
    split = json.loads((Path(__file__).resolve().parents[1] / 'formal_split_seed2861.json').read_text())
    result = run_trial(FakeRuntime(), split, TrialConfig(7351, 32, 32, 1024), tmp_path)
    assert all(arm['offline']['pairs'] == 7872 for arm in result['arms'].values())
    assert all(arm['terminal_test']['pairs'] == 256 for arm in result['arms'].values())
    assert result['physical']['offline_pairs'] == 11840
    assert all(arm['pool_size'] == 64 for arm in result['arms'].values())
