from pathlib import Path

import pytest

from joint_campaign_scoreboard import phase_state, rescue_summary


def test_rescue_is_conditional_on_the_immutable_k50_zero_hit_set():
    rows = [
        {'q': 0, 'correct': True, 'full_answer_coverage': True},
        {'q': 1, 'correct': False, 'full_answer_coverage': True},
        {'q': 2, 'correct': True, 'full_answer_coverage': True},
        {'q': 3, 'correct': False, 'full_answer_coverage': False},
    ]
    result = rescue_summary(rows, [1, 2, 3], {3})
    assert result['winner_qids'] == [2]
    assert result['any_correct_qids'] == [1, 2]
    assert result['against_redraw_k50']['accuracy_delta_pp'] == 0
    assert result['against_redraw_k50']['rescued'] == result['against_redraw_k50']['lost'] == 1
    with pytest.raises(ValueError, match='ordered'):
        rescue_summary(list(reversed(rows)), [1, 2, 3], {3})


def test_phase_only_marks_online_policies_from_actual_receipts(tmp_path):
    result = phase_state(tmp_path)
    assert result['online_k50_completed'] == []
    assert result['current'] is None


def test_zero_shot_receipt_checks_split_and_zero_label_use(tmp_path):
    from formal_discovery import atomic_json, digest
    from joint_campaign_scoreboard import zero_shot_state

    manifest = {'task': 'countdown', 'test_count': 256, 'support_count': 0,
                'dev_count': 0, 'split_sha256': 'freeze', 'archived_k50_sha256': 'base',
                'discovery_gpu_s': 0}
    atomic_json(tmp_path / 'contract.json', manifest)
    assert zero_shot_state(tmp_path, 'countdown', {'freeze'}, 'base')['status'] == 'RUNNING'
    with pytest.raises(ValueError, match='frozen'):
        zero_shot_state(tmp_path, 'countdown', {'another'}, 'base')
    atomic_json(tmp_path / 'summary.json', {'status': 'PARTIAL', 'results': [{'name': 'malformed'}],
                                           'contract_sha256': digest(tmp_path / 'contract.json')})
    with pytest.raises(ValueError, match='ballot'):
        zero_shot_state(tmp_path, 'countdown', {'freeze'}, 'base')


def test_same_center_replay_drift_separates_identical_from_relocated_terms(tmp_path):
    from formal_discovery import atomic_json
    from joint_campaign_scoreboard import center_replay_drift

    rows = [{'q': 0, 'answer': '1', 'correct': True}, {'q': 1, 'answer': '', 'correct': False}]
    for cid in (32, 33):
        atomic_json(tmp_path / f'static_w2_{cid:04d}.json', {'terms': [[cid, .001]], 'rows': rows})
    atomic_json(tmp_path / 'adaptive_w2_0032.json', {'terms': [[32, .001]], 'rows': [
        {'q': 0, 'answer': '0', 'correct': False}, rows[1]]})
    atomic_json(tmp_path / 'adaptive_w2_0033.json', {'terms': [[1, .001], [33, .001]], 'rows': rows})
    result = center_replay_drift(tmp_path, 2)
    assert result['same_center_pairs'] == 1
    assert result['different_center_pairs'] == 1
    assert result['answer_mismatches'] == result['correctness_mismatches'] == 1
    assert result['matched_ballots'] == 2


def test_zero_shot_status_reads_latest_failed_attempt_without_stale_error(tmp_path):
    from joint_campaign_scoreboard import zero_shot_queue_state

    log = tmp_path / 'queue.log'
    log.write_text('STARTING countdown GPU 2\n[rank0]: torch.OutOfMemoryError: GPU out of memory\n')
    assert zero_shot_queue_state(log)['failure'] == 'CUDA OOM'
    log.write_text(log.read_text() + 'STARTING countdown GPU 2\nmodel load completed\n')
    assert zero_shot_queue_state(log)['failure'] is None


def test_zero_shot_dispatch_reports_waiting_after_oom_over_stale_run(tmp_path):
    from formal_discovery import atomic_json
    from joint_campaign_scoreboard import zero_shot_state

    atomic_json(tmp_path / 'contract.json', {'task': 'gsm8k', 'test_count': 256, 'support_count': 0,
        'dev_count': 0, 'split_sha256': 'freeze', 'archived_k50_sha256': None, 'discovery_gpu_s': 0})
    atomic_json(tmp_path / 'status.json', {'state': 'RUNNING'})
    atomic_json(tmp_path / 'dispatch_status.json', {'state': 'WAITING_FOR_GPU_AFTER_OOM', 'gpu': 3, 'attempt': 1})
    result = zero_shot_state(tmp_path, 'gsm8k', {'freeze'})
    assert result['status'] == 'WAITING_FOR_GPU_AFTER_OOM'
    assert result['dispatch_status']['gpu'] == 3


def test_migration_handoff_requires_local_receipt_hashes():
    from joint_campaign_scoreboard import migration_trim_status

    marker = {'status': 'TRIMMED_AFTER_FIRST_PAIR', 'manifest_sha256': 'manifest',
              'arms': {branch: {'receipt_sha256': branch, 'zero_flips_rechecked': True}
                       for branch in ('static', 'adaptive')}}
    assert migration_trim_status(marker, {}, 'manifest') == 'TRIMMED_RECEIPTS_SYNCING'
    arms = {f'w2_{branch}_k10_greedy': {'receipt_sha256': branch}
            for branch in ('static', 'adaptive')}
    assert migration_trim_status(marker, arms, 'manifest') == 'TRIMMED_AFTER_FIRST_PAIR'
    arms['w2_static_k10_greedy']['receipt_sha256'] = 'changed'
    with pytest.raises(ValueError, match='handoff'):
        migration_trim_status(marker, arms, 'manifest')


def test_formal_bks_terminal_progress_does_not_require_counters():
    from joint_campaign_scoreboard import formal_bks_progress

    assert formal_bks_progress({'phase': 'random', 'done': 94, 'total': 97}) == 'random 94/97'
    assert formal_bks_progress({'phase': 'discovery_complete'}) == 'discovery_complete'
