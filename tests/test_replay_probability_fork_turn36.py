import pytest

from replay_probability_fork_turn36 import measured_head_s, check_origins


def test_replay_charges_only_archived_head_measurements():
    h = {'first_phase':{'generation_s':12.5,'readout_s':.5}}
    assert measured_head_s(h)==13.0
    with pytest.raises(ValueError):
        measured_head_s({'first_phase':{'generation_s':12.5,'readout_s':-1}})


def test_replay_origin_requires_a_hard_stop_before_fork():
    original = {'status':'RUNNING','arm':'gated_random_pos_fork',
                'done':['base_k12','gated_resample']}
    check_origins(original, {'base_k12':{},'gated_resample':{}})
    with pytest.raises(ValueError,match='two completed'):
        check_origins(original, {'base_k12':{},'gated_resample':{},'gated_entropy_fork':{}})
