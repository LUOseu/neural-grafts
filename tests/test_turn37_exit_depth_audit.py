from pathlib import Path

import pytest

from turn37_exit_depth_audit import parse_prior_selection, validate_depth_contract


def test_prior_selection_sha_inventory_requires_exact_frozen_paths(tmp_path):
    from turn37_exit_depth_audit import PIN_PATHS
    p=tmp_path/'prior_selection_sha256s.txt'
    p.write_text(f"{'a'*64}  {PIN_PATHS['selected_k4']}\n{'b'*64} *{PIN_PATHS['dpo_checkpoint']}\n")
    assert parse_prior_selection(p)=={'selected_k4':'a'*64,'dpo_checkpoint':'b'*64}
    p.write_text(p.read_text()+f"{'a'*64}  {PIN_PATHS['selected_k4']}\n")
    with pytest.raises(ValueError,match='duplicate'):
        parse_prior_selection(p)


def test_depth_must_be_explicitly_selected_after_development_and_keep_checkpoint():
    from turn37_exit_eval_audit import DECODE_SEED, DEV_SHA, GPU_UUID
    device={'gpu_uuid':GPU_UUID,'vllm':'0.8.5.post1','vllm_engine':'V0','max_tokens':2048,'temperature':.6,'top_p':.95}
    prior={'contract':{'checkpoint_sha256':'k','training_summary_sha256':'t','decoding':'same'},'device':device}
    c={'arm':'dpo','k_modes':['sample_k8','sample_k12'],'seed':DECODE_SEED,'dev_sha256':DEV_SHA,
       'checkpoint_sha256':'k','training_summary_sha256':'t','decoding':'same','checkpoint_path':'dpo.pt',
       'post_dev_selection_probe':True,'locked_loaded':False,'grade_excluded_from_service_wall':True,
       'exact_zero_head':False,'sample_k1':'independent'}
    s={'arm':'dpo','status':'COMPLETE','device':device,'receipt_sha256':{'sample_k8':'8','sample_k12':'12'}}
    validate_depth_contract(c,s,prior)
    with pytest.raises(ValueError,match='after-dev'):
        validate_depth_contract(c|{'post_dev_selection_probe':False},s,prior)
    with pytest.raises(ValueError,match='checkpoint'):
        validate_depth_contract(c|{'checkpoint_sha256':'other'},s,prior)
