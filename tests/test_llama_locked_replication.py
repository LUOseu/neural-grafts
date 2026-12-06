import pytest

from formal_discovery import atomic_json, digest
from llama_locked_replication import support_prompts, support_calibration


def test_support_export_accepts_no_gold_and_rejects_gold(tmp_path):
    path=tmp_path/'support.json'
    prompts=[{'source_row_id':str(q),'level':5,'messages':[{'role':'user','content':f'Question {q}'}]} for q in range(120)]
    atomic_json(path, {'support':prompts})
    assert support_prompts(path,digest(path))==prompts
    prompts[0]['ground_truth']='13'
    atomic_json(path, {'support':prompts})
    with pytest.raises(ValueError,match='labels'):
        support_prompts(path,digest(path))


def test_model_specific_calibration_uses_only_finite_preanswer_support():
    stats=support_calibration([None,9.,11.,None],4)
    assert stats=={'count':4,'finite':2,'support_mean':10.,'support_std':1.,'beta':.25,'score_clip':2.,
                   'scale':1000,'missing':'neutral'}
    with pytest.raises(ValueError,match='complete support score ledger'):
        support_calibration([9.,11.],4)
