from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from turn38_peft_depth import depth_targets, loss_and_ticket_grad, pick_checkpoint


def test_reused_ticket_derivative_matches_equal_pair_dpo():
    a = {0:-.88,1:-1.2,2:-1.9}
    ref = {0:-1.,1:-1.1,2:-1.8}
    pairs = [(0,1),(0,2)]
    loss,grad = loss_and_ticket_grad(a,ref,pairs)
    want = sum(float(np.logaddexp(0,-10*((a[g]-ref[g])-(a[b]-ref[b])))) for g,b in pairs)/2
    assert loss == pytest.approx(want)
    eps = 1e-5
    for slot in a:
        one = loss_and_ticket_grad(a|{slot:a[slot]+eps},ref,pairs)[0]
        two = loss_and_ticket_grad(a|{slot:a[slot]-eps},ref,pairs)[0]
        assert grad[slot] == pytest.approx((one-two)/(2*eps),abs=1e-7)
    assert sum(grad.values()) == pytest.approx(0.)


def test_calibration_prefers_kl_window_then_loss_and_budget():
    below = {'epoch':1,'kl':{'mean_nats':.001},'question_equal_dpo_loss':.3}
    window = {'epoch':2,'kl':{'mean_nats':.02},'question_equal_dpo_loss':.5}
    excess = {'epoch':3,'kl':{'mean_nats':.051},'question_equal_dpo_loss':.1}
    assert pick_checkpoint([below,window,excess])==window
    assert pick_checkpoint([below,excess])==below
    assert pick_checkpoint([excess]) is None


def test_depth_geometry_only_addresses_last_two_transformer_blocks():
    assert len(depth_targets('full_peft'))==56
    tail=depth_targets('last2_exit32')
    assert tail=={f'model.layers.{i}.self_attn.{name}' for i in (26,27) for name in ('q_proj','v_proj')}
