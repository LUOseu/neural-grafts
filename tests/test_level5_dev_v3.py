import pytest

from level5_dev_v3 import (
    CalibrationBlocked, choose_frozen_teacher, partition_prefixes, require_final_teacher,
)


def test_prefix_panels_have_disjoint_control_questions_and_no_label_feature():
    shared = {'questions': [[{'q': q, 'member': slot, 'token_ids': [4, 2, 1],
                              'outcomes': {'2048': {'pre_boxed_step': 3, 'normalized_correct': True}}}
                             for slot in range(4)] for q in range(64)]}
    calibration, heldout = partition_prefixes(shared)
    assert {q for q, _, _ in calibration} == set(range(16))
    assert {q for q, _, _ in heldout} == set(range(16, 64))
    assert sum(len(p) for _, _, p in calibration) == 128
    assert sum(len(p) for _, _, p in heldout) == 192


def test_support_smaller_kl_may_pass_but_holdout_drift_blocks():
    support = {'matched': False, 'eligible': False, 'noise_floor_verified': True, 'noise_pass': True}
    fit = {'matched': True, 'eligible': True, 'noise_floor_verified': True, 'noise_pass': True}
    assert require_final_teacher(support, fit, fit)
    with pytest.raises(CalibrationBlocked, match='KL band'):
        require_final_teacher(support, fit, support)
    with pytest.raises(CalibrationBlocked, match='noise guard'):
        require_final_teacher(support | {'noise_pass': False}, fit, fit)


def test_choose_teacher_has_no_dev48_dependency_or_random_teacher():
    def status(eligible=True, ps=True):
        return {'dev16': {'eligible': eligible, 'noise_floor_verified': True},
                'support': {'noise_floor_verified': True, 'noise_pass': ps}}
    candidates = {'l14_positive': status(False), 'l14_negative': status(ps=False),
                  'l27_positive': status(), 'l14_random': status(),
                  'l27_negative': status()}
    assert choose_frozen_teacher(candidates) == 'l27_positive'
    with pytest.raises(CalibrationBlocked, match='before the independent'):
        choose_frozen_teacher({'l14_random': status(), 'l27_positive': status(False)})


def test_audit_failure_is_after_teacher_freeze_and_before_any_free_rollout(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import level5_dev_v3 as driver
    import level5_rollout
    from formal_discovery import atomic_json

    dev, support = tmp_path/'dev.json', tmp_path/'support.json'
    provenance = {'parent_formal_split_sha256':'same-study'}
    atomic_json(dev,{'dev':[{'source_row_id':str(i),'level':5} for i in range(64)],'provenance':provenance})
    atomic_json(support,{'support':[],'provenance':provenance})
    events=[]
    fit, audit = [(0,[1],[0])],[(16,[2],[0])]
    monkeypatch.setattr(driver,'copy_verified_stage',lambda *_:'reuse-sha')
    monkeypatch.setattr(driver,'read_support',lambda *_:([],{}))
    monkeypatch.setattr(driver,'runtime',lambda *_:None)
    monkeypatch.setattr(driver,'partition_prefixes',lambda *_:(fit,audit))
    monkeypatch.setattr(driver,'select_prefixes',lambda *_,**__:[])
    monkeypatch.setattr(driver,'freeze_teacher',
        lambda _engine,_kind,_rows,_sites,_train,points,_output,_provenance:
        (events.append(('freeze',points)) or ({},{'selected':'synthetic'})))

    def block(_engine,_kind,_teacher,_selection,points,_output):
        events.append(('audit', points))
        raise CalibrationBlocked('fake independent strength drift')

    def rollout(*_, stage, **__):
        events.append(('rollout',stage))
        return {}

    monkeypatch.setattr(driver,'audit_teacher',block)
    monkeypatch.setattr(level5_rollout,'run_stage',rollout)
    monkeypatch.setattr(driver,'fit_output_ladder',lambda *_,**__:pytest.fail('fit after failed gate'))
    args=SimpleNamespace(mode='residual',dev_manifest=dev,support_manifest=support,support_run=tmp_path,
                         shared=tmp_path,out=tmp_path/'out')
    with pytest.raises(CalibrationBlocked,match='independent strength'):
        driver.run(args)
    assert events == [('rollout','shared'),('freeze', fit),('audit', audit)]
