import numpy as np
import pytest

from empirical_bayes_vote import eb_weights, estimate_shrinkage, replay_ballots


def test_noise_dominated_accuracy_keeps_all_votes_identical():
    support = np.tile([0, 0, 1, 1], (3, 12))
    support[0, 0] = 1
    estimate = estimate_shrinkage(support)
    weights = eb_weights(support)
    assert estimate['between_expert_variance'] < estimate['binomial_estimation_variance']
    assert estimate['prior_signal_variance'] == estimate['eta'] == 0
    assert weights.tolist() == [weights[0]] * 3
    assert min(weights) > 0


def test_clear_support_signal_produces_positive_integer_weights_even_for_zero_accuracy():
    support = np.array([[1] * 100, [1] * 50 + [0] * 50, [0] * 100])
    estimate = estimate_shrinkage(support)
    weights = eb_weights(support)
    assert 0.99 < estimate['eta'] < 1
    assert weights.dtype.kind == 'i'
    assert weights[0] > weights[1] > weights[2] > 0


def test_fixed_priority_and_abstention_survive_reordering_and_certification():
    groups = np.array([[0, -1, 0, -1], [1, 1, 0, -1], [2, 1, 1, -1]])
    correct = np.array([[False, False, True, False], [False, True, True, False], [True, True, False, False]])
    support = np.full((3, 8), False)
    prior = np.array([2, 0, 1])
    result = replay_ballots(support, support, groups, correct, prior)
    assert result['methods']['uniform']['accuracy_pct'] == 75
    assert result['methods']['eb']['accuracy_pct'] == 75
    assert result['methods']['eb']['answer_changes_vs_uniform'] == 0
    assert result['methods']['eb']['exact_flips'] == 0


def test_identical_support_per_repeat_is_required_when_expert_tickets_repeat():
    roster = np.array([[1] * 10, [0] * 10, [0] * 10])
    ids = np.array([1, 1, 2])
    with pytest.raises(ValueError, match='support'):
        replay_ballots(roster, roster, np.ones((3, 2), dtype=int), np.ones((3, 2), dtype=bool),
                       np.arange(3), ids)


def test_dual_replay_requires_the_original_frozen_pool(tmp_path):
    from empirical_bayes_vote import replay_dual
    from formal_discovery import atomic_json

    pool = tmp_path / 'discovery.json'
    atomic_json(pool, {'primary': {'candidates': [{'correct': [1, 0]}]}})
    dual = tmp_path / 'dual'
    atomic_json(dual / 'contract.json', {'pool_sha256': 'different-pool'})
    with pytest.raises(ValueError, match='frozen pool'):
        replay_dual(pool, dual)


def test_factorial_replays_only_complete_tickets_and_skips_unweighted_base(tmp_path):
    from empirical_bayes_vote import replay_factorial
    from formal_discovery import atomic_json, digest

    source = tmp_path / 'discovery.json'
    candidates = [{'correct': [0, 0, 1, 1]}, {'correct': [1, 0, 1, 0]}]
    atomic_json(source, {'primary': {'candidates': candidates}})
    run = tmp_path / 'factorial'
    policy = {'name': 'tandem_2x2', 'tickets': [[0, 0], [0, 1], [1, 0], [1, 1]], 'temperature': .3}
    base = {'name': 'base_1x20', 'tickets': [[-1, i] for i in range(20)], 'temperature': .3}
    atomic_json(run / 'contract.json', {'pool_sha256': digest(source), 'rules': [policy, base]})
    for ticket in policy['tickets'][:-1]:
        i, draw = ticket
        rows = [{'member': (i + 1) * 20 + draw, 'q': 0, 'answer': '2', 'correct': True}]
        atomic_json(run / 'dev' / f'candidate{i}_draw{draw}_t0.3.json', {'rows': rows})
    result = replay_factorial(source, run)
    assert result['dev_rosters']['tandem_2x2']['status'] == 'PENDING_BALLOTS'
    atomic_json(run / 'dev' / 'candidate1_draw1_t0.3.json', {'rows': [rows[0] | {'member': 41}]})
    result = replay_factorial(source, run)
    assert result['dev_rosters']['tandem_2x2']['estimate']['unique_experts'] == 2
    assert result['dev_rosters']['tandem_2x2']['methods']['eb']['exact_flips'] == 0
    assert result['test_rosters']['tandem_2x2']['status'] == 'PENDING_BALLOTS'
    assert 'base_1x20' not in result['dev_rosters']
