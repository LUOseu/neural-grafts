import turn41_eval_audit as audit


def test_countdown_pairs_use_same_received_arm_and_frozen_training_summary(monkeypatch):
    dev = [{'source_row_id': f'dev:{i}'} for i in range(64)]
    fit = {'checkpoint_sha256': {'adapter': 'example'}}
    monkeypatch.setattr(audit, 'judges', lambda: (None, 'official grader'))

    def read_arm(run, arm, questions, grade, training):
        assert questions is dev and grade == 'official grader'
        assert training == ({'summary': fit} if arm == 'last4' else None)
        scores = {
            'official_verified_coverage': arm == 'last4',
            'official_plurality_representative_correct': arm == 'last4',
            'certainty_tie_author_verified': arm == 'last4',
        }
        modes = {mode: {'per_question': [scores.copy() for _ in questions]} for mode,_,_ in audit.MODES}
        sentinel = {'same_token_ids':8,'tickets':8,'plain_service_s':10.,'observed_service_s':12.}
        return {'contract':{'certainty_sentinel':sentinel},'modes':modes}

    monkeypatch.setattr(audit, 'read_countdown_eval', read_arm)
    bank, effects = audit.countdown_eval(None, {'last4':{'fit':fit}}, ['last4'], dev)
    assert abs(bank['base']['same_pass_observer_overhead_fraction']-.2) < 1e-12
    assert effects['last4']['sample_k10']['official_verified_coverage']['accuracy_delta_pp'] == 100.
