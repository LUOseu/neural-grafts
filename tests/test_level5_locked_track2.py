import hashlib
import json
from pathlib import Path
import sys

import pytest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from level5_locked_track2 import check_release, frozen_artifacts
from level5_locked_track2_prefix import position_bank, summarize


def test_gate_rejects_bad_freeze_before_looking_up_locked_manifest(tmp_path):
    freeze = tmp_path/'freeze.json'
    freeze.write_text('{"locked_manifest_sha256":"fixture"}')
    with pytest.raises(ValueError,match='freeze hash'):
        check_release(freeze,'wrong',tmp_path/'missing_locked_manifest.json')


def test_really_frozen_controller_choices_and_source_gates():
    base = Path(__file__).resolve().parents[1]/'gpu_runs/method_sprint/a6000'
    roots = {'lora':base/'level5_dev_v5/lora','residual':base/'level5_dev_v7/residual'}
    files = [path for folder in roots.values() for path in folder.rglob('*') if path.is_file() and
             (path.name in ('teacher_frozen.npz','teacher_dense_audit.json','teacher_fit.json','driver_contract.json',
                            'prefix_results.json','rank0_fitted.npz','rank8_conditional.npz'))]
    signed = {str(path.relative_to(base.parents[2])):hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    plan = frozen_artifacts(roots,signed)
    assert plan['lora_rank0']['scale'] == 4.839494705200195
    assert plan['lora_rank8']['scale'] == 3.4439163208007812
    assert plan['residual_rank0']['scale'] == 6.266338348388672
    assert plan['residual_rank8']['scale'] == 3.9859619140625
    assert set(plan) == {'base','peft12','lora_rank0','lora_rank8','residual_plus','residual_minus',
                         'residual_rank0','residual_rank8'}


def test_locked_prefix_schedule_covers_even_immediate_answer_and_never_crosses_box():
    shared = {'questions':[[{'q':q,'member':0,'token_ids':list(range(50)),
                             'outcomes':{'2048':{'pre_boxed_step':marker}}}]
                           for q,marker in enumerate((33,0,None))]}
    bank = position_bank(shared)
    assert len(bank) == 3 and bank[1] == (1,[],[0],True)
    assert len(bank[0][2]) == 32 and max(bank[0][2]) < 33
    assert max(bank[2][2]) < 50 and bank[2][3] is False


def test_exact_tail_uses_all_positions_and_question_equal_kl():
    first = np.zeros((99,5)); second = np.array([[9.,0.,1.,0.,0.]])
    result = summarize([first,second])
    assert result['positions'] == 100 and result['questions'] == 2
    assert result['base_to_arm_kl'] == 4.5
    assert result['kl_tail']['largest_1_pct_mass_share'] == 1.
    assert result['kl_tail']['largest_5_pct_mass_share'] == 1.
