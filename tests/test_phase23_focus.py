from pathlib import Path

import pytest

from formal_discovery import atomic_json, digest
from phase23_focus import AC_NAME, validated_ac_receipt, build_plan


def test_focus_checks_full_online_ac_and_retains_original_policy(tmp_path):
    source = tmp_path/'source'
    results = tmp_path/'results'
    stopping = results/'source_phase2/stopping'
    atomic_json(source/'split.json', {'test': [{}] * 256})
    atomic_json(source/'serving/settings.json', {'split_sha256': digest(source/'split.json')})
    atomic_json(source/'serving/calibration.json', {'50': {'selected_temperature': .3}})
    runner = tmp_path/'phase2_stopping.py'
    runner.write_text('frozen')
    policy = {'name':'ac_beta', 'block':1, 'threshold': .9}
    frozen = {'k': 50, 'split_sha256': digest(source/'split.json'),
              'runner_sha256': digest(runner),
              'formal_serving_settings_sha256': digest(source/'serving/settings.json'),
              'frozen_on_dev': {'ac_beta': {'policy':policy}}}
    atomic_json(stopping/'policy_k50.json', frozen)
    assert validated_ac_receipt(source, results, runner) is None
    path = stopping/AC_NAME
    online = [{'q':q,'member':0} for q in range(256)]
    tail = [{'q':q,'member':k} for k in range(1,50) for q in range(256)]
    record = {'policy_sha256': digest(stopping/'policy_k50.json'),'k':50,'temperature':.3,
              'ingress':16,'policy':policy,'online_ballots':online,'online': {
                  'questions':[{'q':q,'calls':1} for q in range(256)],'allocated_gpu_s':120,
              },'audit': {'rows':tail,'omitted_calls':len(tail),'allocated_gpu_s':48}}
    atomic_json(path, record)
    assert validated_ac_receipt(source, results, runner)['sha256']==digest(path)
    record['audit']['rows'].pop()
    atomic_json(path, record)
    with pytest.raises(ValueError, match='complete'):
        validated_ac_receipt(source, results, runner)


def test_focus_prioritizes_both_base_anchors_before_remaining_discovery(tmp_path):
    root=Path(tmp_path)
    plan=build_plan(root/'source',root/'results',root/'original', root/'checkout')
    assert [job[0] for job in plan] == [
       'qwen7b_gsm8k_seed2861_base','mistral7b_countdown_seed2861_base',
       'qwen7b_gsm8k_seed2861','mistral7b_countdown_seed2861']
    assert '--gpus' in plan[2][1][0]
    assert plan[2][1][0][plan[2][1][0].index('--gpus')+1] == '0'
