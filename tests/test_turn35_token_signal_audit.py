import numpy as np
import pytest

from turn35_token_signal_audit import (
    Ticket, choose_support_readouts, prune_ticket, prune_replay, readout_scores, vote,
)


def ticket(slot, answer, correct, certainty, *, entropy=None, box=None):
    data = np.asarray(certainty, dtype=float)
    return Ticket(slot, answer, correct, data, np.asarray(entropy if entropy is not None else data), box)


def test_top_entropy_and_bottom_certainty_are_distinct_from_matched_count():
    trace = ticket(1, 'x', True, np.arange(100, dtype=float),
                   entropy=np.r_[np.ones(80), np.zeros(20)], box=80)
    scores = readout_scores(trace, 'stable-q')
    assert scores['pre_boxed_mean'] == 39.5
    assert scores['pre_boxed_bottom_certainty_05'] == 1.5
    assert scores['pre_boxed_bottom_certainty_10'] == 3.5
    assert scores['pre_boxed_rolling_min_32'] == 15.5
    assert scores['pre_boxed_rolling_min_64'] == 31.5
    assert scores['pre_boxed_rolling_min_128'] is None
    assert scores['first_32'] == 15.5
    assert scores['entropy_top_05'] == 1.5
    assert scores['entropy_bottom_05'] == 1.5  # stable early offset for equal entropy
    assert 0 <= scores['entropy_random_05'] <= 79
    assert readout_scores(trace, 'stable-q') == scores


def test_boxless_and_prefix_score_boundaries_are_distinct():
    trace = ticket(0, '', False, np.ones(100), box=None)
    scores = readout_scores(trace, 'q')
    assert scores['pre_boxed_mean'] is None and scores['entropy_top_05'] is None
    assert scores['first_32'] == scores['first_64'] == 1
    assert scores['first_128'] is None


def test_prune_returns_earliest_causal_crossing_and_counts_generations():
    trace = ticket(0, 'x', True, [4, 4, 0, 0, 100, 100], box=1)
    changed_future = ticket(0, 'anything', False, [4, 4, 0, 0, 20, 4], box=None)
    assert prune_ticket(trace, 2, 2.) == prune_ticket(changed_future, 2, 2.) == 4
    assert prune_ticket(trace, 3, 1.) is None
    ended = ticket(0, 'x', True, [4, 0, 0], box=1)
    assert prune_ticket(ended, 2, 2.) is None  # only final committed token crossed
    assert prune_ticket(ended, 2, 2.1) == 2


def test_vote_removes_whole_slot_and_never_reuses_killed_correct_answer():
    rows = [ticket(0, 'good', True, [0.,0.,1.]), ticket(1, 'bad', False, [9.,9.,1.]),
            ticket(2, 'good', True, [0.,0.,1.]), ticket(3, '', False, [9.,9.,1.])]
    assert vote(rows)['winner'] == 'good'
    assert vote(rows, {0,2})['winner'] == 'bad'
    assert vote(rows, {0,2})['coverage'] is False
    assert vote(rows, {0,1,2})['winner'] == ''
    out = prune_replay({'q':rows}, 2, 1.)
    assert out['questions']['q']['stop_after'] == {'0':2,'2':2}
    assert out['aggregate']['saved_tokens'] == 2
    assert out['aggregate']['winner_losses'] == 1
    assert out['aggregate']['coverage_losses'] == 1
    assert out['aggregate']['killed_correct_tickets'] == 2
    assert out['questions']['q']['matched_random']['subsets'] == 6


def test_chronological_tie_keeps_earliest_surviving_vote():
    rows = [ticket(0, 'x', True, [1.,2.]), ticket(1, 'y', False, [1.,2.]),
            ticket(2, 'x', True, [1.,2.]), ticket(3, 'y', False, [1.,2.])]
    assert vote(rows)['winner'] == 'x'
    assert vote(rows, {0,3})['winner'] == 'y'
    with pytest.raises(ValueError, match='inconsistent'):
        vote([rows[0], ticket(1, 'x', False, [1.])])


def test_support_selection_uses_gain_on_one_common_population_and_stable_order():
    features = ['pre_boxed_mean','entropy_top_05','entropy_top_10','first_32']
    rows = {
        'q1': {'pre_boxed_mean': .3, 'entropy_top_05': .7, 'entropy_top_10': .7, 'first_32': .8},
        'q2': {'pre_boxed_mean': .7, 'entropy_top_05': .3, 'entropy_top_10': .3, 'first_32': .9},
    }
    result = choose_support_readouts(rows, features)
    assert result['selected_eta'] == 'entropy_top_05'
    assert result['selected_overall'] == 'first_32'
    assert result['common_question_count'] == 2
    assert result['all_auc']['pre_boxed_mean'] == .5


def test_main_writes_support_freeze_before_reading_dev(tmp_path, monkeypatch):
    import sys
    import turn35_token_signal_audit as run

    out = tmp_path/'report'
    examples = [ticket(i, 'wrong' if i < 2 else 'correct', i == 2, np.ones(130) * (i + 1), box=129)
                for i in range(3)]
    calls = []

    def load(source, panel, manifest):
        calls.append(panel)
        if panel == 'dev':
            frozen = run.read_json(out/'support_frozen.json')
            assert frozen['status'] == 'FROZEN_SUPPORT_ONLY'
            assert frozen['support']['questions'] == 120
            raise FileNotFoundError('simulated an unpublished dev receipt')
        return {'support-q': examples}, {'questions': 120}

    monkeypatch.setattr(run, 'load_panel', load)
    monkeypatch.setattr(sys, 'argv', ['signal-audit', '--source', str(tmp_path/'archive'), '--out', str(out)])
    with pytest.raises(FileNotFoundError, match='unpublished dev'):
        run.main()
    assert calls == ['support', 'dev']
    with pytest.raises(FileNotFoundError, match='unpublished dev'):
        run.main()  # unchanged frozen configuration must resume cleanly


def test_load_panel_enforces_receipt_hash_and_trace_alignment(tmp_path, monkeypatch):
    import turn35_token_signal_audit as run

    manifest = tmp_path/'support.json'
    run.atomic_json(manifest, {'support': [{'source_row_id': 'q0'}], 'provenance': {}})
    monkeypatch.setitem(run.PANELS, 'support', (1, run.digest(manifest)))
    receipt = tmp_path/'support/receipts/q0000.json'
    row = {'q': 0, 'slot': 0, 'tokens': 2, 'source_row_id': 'q0', 'normalized_key': 'a',
           'normalized_correct': True, 'token_ids': [7, 8], 'pre_boxed_step': 1,
           'entropy_trace_fp32': [1, 0.5], 'certainty_trace_fp32': [0.5, 1],
           'chosen_raw_logprob_trace_fp32': [-2., -.5]}
    run.atomic_json(receipt, {'rows': [row | {'slot': slot} for slot in range(run.K)]})
    summary = {'status': 'COMPLETE', 'panel': 'support', 'k': run.K, 'generated_tokens': run.K * 2,
               'source_panel_sha256': run.digest(manifest), 'formal_split_sha256': run.FORMAL_SPLIT_SHA,
               'source_row_ids': ['q0'], 'receipt_sha256': {receipt.name: run.digest(receipt)}}
    path = tmp_path/'support/summary.json'
    run.atomic_json(path, summary)
    bank, source = run.load_panel(tmp_path, 'support', manifest)
    assert list(bank) == ['q0'] and len(bank['q0']) == run.K and source['summary_sha256'] == run.digest(path)
    run.atomic_json(receipt, {'rows': [row | {'certainty_trace_fp32': [0.5]}]})
    with pytest.raises(ValueError, match='SHA mismatch'):
        run.load_panel(tmp_path, 'support', manifest)
    summary['receipt_sha256'][receipt.name] = run.digest(receipt)
    run.atomic_json(path, summary)
    with pytest.raises(ValueError, match='alignment failed'):
        run.load_panel(tmp_path, 'support', manifest)


def test_whole_answer_filtering_matches_eligibility_and_revotes():
    from turn35_token_signal_audit import filter_replay

    traces = {'q': [ticket(0, 'bad', False, [0., 1., 2.]), ticket(1, 'good', True, [1., 2., 3.]),
                    ticket(2, 'bad', False, [2., 3., 4.]), ticket(3, '', False, [3., 4., 5.])]}
    scores = {'q': [{'feature': .2, 'pre_boxed_mean': .9}, {'feature': .3, 'pre_boxed_mean': .1},
                    {'feature': None, 'pre_boxed_mean': .8}, {'feature': 0., 'pre_boxed_mean': 0.}]}
    out = filter_replay(traces, scores, 'feature', 1, ('pre_boxed_mean',))
    row = out['questions']['q']
    assert row['common_eligible_slots'] == [0, 1]
    assert row['filtered']['feature']['dropped'] == [0]
    assert row['filtered']['pre_boxed_mean']['dropped'] == [1]
    assert row['baseline']['winner'] == 'bad' and row['filtered']['feature']['winner'] == 'good'
    assert row['filtered']['pre_boxed_mean']['coverage'] is False
    assert out['aggregate']['feature']['winner_vs_uniform_pp']['mean'] == 100
    assert out['aggregate']['feature']['winner_vs_pre_boxed_mean_pp']['mean'] == 100
    assert out['aggregate']['feature']['removed_votes'] == out['aggregate']['seeded_random']['removed_votes'] == 1


def test_complete_report_has_signed_freeze_and_chronological_results(tmp_path, monkeypatch):
    import sys
    import turn35_token_signal_audit as run

    def load(source, panel, manifest):
        profile = np.r_[np.full(65, 8.), np.full(64, 1.), np.full(20, 4.)]
        group = [run.Ticket(i, 'correct' if i % 4 == 0 else 'wrong', i % 4 == 0,
                           profile + i/10, profile[::-1], 145, -profile/10)
                 for i in range(run.K)]
        return {f'{panel}-q{i}': group for i in range(3)}, {'questions': 3, 'panel': panel}

    out = tmp_path/'report'
    monkeypatch.setattr(run, 'load_panel', load)
    monkeypatch.setattr(sys, 'argv', ['signal-audit', '--source', str(tmp_path/'archive'), '--out', str(out)])
    run.main()
    data = run.read_json(out/'summary.json')
    assert data['status'] == 'COMPLETE'
    assert data['calibration_sha256'] == run.digest(out/'support_frozen.json')
    assert list(data['dev']['features_by_question']) == ['dev-q0', 'dev-q1', 'dev-q2']
    assert 'Matched controls' in (out/'summary.md').read_text()
    assert data['dev']['uniform_baseline']['covered'] == 3
    assert data['dev']['uniform_baseline']['correct'] == 0
    run.main()
