
import pytest

from bks_first_pair_handoff import recheck_serving, same_center


def one_question(first, second, winner):
    return {'k': 2, 'temperature': 0., 'weight_mass': [1, 1], 'fixed_tie_priority': [0, 1],
            'voter_ids': [3, 4], 'decoded_rows': [first], 'vote_identity': {'checked': True, 'flips': 0,
            'audit_rows': [second]}, 'questions': [{'q': 0, 'answer': winner, 'correct': winner == '7',
                                                    'full_answer_coverage': True, 'calls': 1}]}


def test_serving_recomputes_full_winner_and_refuses_bad_certificates():
    first = {'q': 0, 'member': 0, 'answer': '7', 'correct': True}
    second = {'q': 0, 'member': 1, 'answer': '8', 'correct': False}
    rec = one_question(first, second, '7')
    assert recheck_serving(rec, 1, 2) == rec['questions']
    rec['questions'][0]['answer'] = '8'
    with pytest.raises(ValueError, match='winner'):
        recheck_serving(rec, 1, 2)


def test_duplicate_completion_is_rejected():
    first = {'q': 0, 'member': 0, 'answer': '7', 'correct': True}
    with pytest.raises(ValueError, match='full ballot matrix'):
        recheck_serving(one_question(first, first, '7'), 1, 2)


def test_same_center_requires_equal_offline_counts_and_unmoved_center():
    def pool(center):
        return {'offline': {'pairs': 7872, 'generated_token_ceiling': 8060928},
                'gates': [{}, {'scout_center_terms': center}], 'terminal_terms': []}

    assert same_center({'adaptive': pool([]), 'static': pool([])})
    assert not same_center({'adaptive': pool([[5, 0.002]]), 'static': pool([])})
    mixed = pool([])
    mixed['offline']['pairs'] += 1
    assert not same_center({'adaptive': mixed, 'static': pool([])})


def test_completed_migration_branch_releases_without_waiting_for_other(tmp_path, monkeypatch):
    import bks_first_pair_handoff as handoff
    from formal_discovery import atomic_json

    ready = tmp_path/'serving/adaptive_w2_k10.json'
    atomic_json(ready, {'receipt': 'adaptive'})
    audited, stopped = [], []
    monkeypatch.setattr(handoff, 'recheck_serving', lambda receipt, n, k: audited.append(receipt['receipt']))
    monkeypatch.setattr(handoff, 'migration_sessions', lambda _: [
        '=thrift_bks_migration_adaptive', '=thrift_bks_migration_static'])
    monkeypatch.setattr(handoff.subprocess, 'run', lambda cmd, check: stopped.append(cmd[-1]))
    assert handoff.release_ready_branches(tmp_path) == ['=thrift_bks_migration_adaptive']
    assert audited == ['adaptive']
    assert stopped == ['=thrift_bks_migration_adaptive']
