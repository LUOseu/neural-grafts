from pathlib import Path

import pytest

import turn42_merge


def test_turn42_publish_records_bf16_diagnostic_as_reporting_only(tmp_path, monkeypatch):
    fit = tmp_path/'fit'
    out = tmp_path/'overlay'
    fit.mkdir()
    monkeypatch.setattr(turn42_merge, 'terminal_fit',
                        lambda *args: ({'fit_summary_sha256':'source'}, {'status':'COMPLETE'}, fit))
    stats = {'elements':1,'changed_elements':0,'fp32_delta_rms':.5,
             'rmse_bf16_rounding':.3,'max_abs_bf16_rounding':.3}

    def stage(base, adapter, out, arm, *, plan_builder):
        out.mkdir()
        (out/'overlay_manifest.json').write_text('{}')
        return {'targets':{'model.layers.26.mlp.up_proj.weight':stats},'generation_cpu_wall_s':1.}

    monkeypatch.setattr(turn42_merge, 'staged_overlay', stage)
    assert turn42_merge.run(Path(tmp_path),fit,out,'math','last2') == 0
    ledger = turn42_merge.read_json(fit/'merge_gate.json')
    assert ledger['status'] == 'COMPLETE'
    assert ledger['rounding_target_met'] is False
    assert ledger['rounding_rule'] == 'reporting_only'
    assert ledger['rounding_to_delta_rms'] == .6


def test_midpoint_cannot_publish_when_formal_kl_early_stop(tmp_path, monkeypatch):
    fit = tmp_path/'fit'
    out = tmp_path/'overlay'
    fit.mkdir()
    monkeypatch.setattr(turn42_merge, 'terminal_fit',
                        lambda *args: ({'fit_summary_sha256':'source'}, {'status':'EARLY_STOP_KL_LIMIT'}, None))
    assert turn42_merge.run(Path(tmp_path),fit,out,'math','last2') == 4
    assert turn42_merge.read_json(fit/'merge_gate.json')['status'] == 'BLOCKED_TRAINING'
    assert not out.exists()


def test_native_fit_relative_midpoint_and_all_hashes_verify(tmp_path, monkeypatch):
    fit = tmp_path/'fit'
    entry = Path('checkpoints')/'step_012'
    midpoint = fit/entry
    (midpoint/'peft').mkdir(parents=True)
    for file in turn42_merge.MID_FILES:
        (midpoint/file).write_text(file)
    files = {name:turn42_merge.file_sha256(midpoint/name) for name in turn42_merge.MID_FILES}
    manifest = midpoint/'manifest.json'
    turn42_merge.atomic_json(manifest, {'step':12,'contract_sha256':'contract',
                                      'step_receipt_sha256':'rollout','files_sha256':files})
    summary = {'status':'COMPLETE','rollout_steps':24,'contract_sha256':'contract',
               'receipt_sha256':{'step_012.json':'rollout'},
               'mid_checkpoint':{'step':12,'path':str(entry),'allocated_gpu_s':1.2,
                                 'manifest_sha256':turn42_merge.file_sha256(manifest)}}
    monkeypatch.chdir(tmp_path)
    contract = {'mid_checkpoint_step':12}
    proof = turn42_merge.verify_midpoint(fit,summary,contract,'countdown')
    assert proof['role'] == 'midpoint_only'
    assert proof['files_sha256'] == files
    (midpoint/'training_state.pt').write_text('altered')
    with pytest.raises(ValueError, match='checkpoint data changed'):
        turn42_merge.verify_midpoint(fit,summary,contract,'countdown')
    summary['mid_checkpoint']['path'] = str(midpoint)
    with pytest.raises(ValueError, match='checkpoint identity'):
        turn42_merge.verify_midpoint(fit,summary,contract,'countdown')
