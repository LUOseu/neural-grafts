import numpy as np

from level5_entropy_heat import (CAL_TEMPERATURES, DEPTH_EDGES, matched_calibration,
                                position_seed, stratified_offsets)


def test_global_high_entropy_gate_not_a_depthwise_threshold():
    # Last depth has nearly all high-entropy positions. The random comparator's
    # rates must retain that imbalance, rather than allocate a tenth per depth.
    entropies=np.arange(40,dtype=float)/20.
    depths=np.repeat(np.array([1,70,500,800]),10)
    counts=len(CAL_TEMPERATURES)
    kl=np.broadcast_to(np.linspace(0,.4,counts),(40,counts))
    result=matched_calibration(np.repeat(np.arange(2),20),depths,entropies,kl)
    assert result['calibration_rate_by_depth'][:3]==[0.,0.,0.]
    assert np.isclose(result['calibration_rate_by_depth'][3],.4)
    assert np.isclose(result['target_global_pre_top_p_kl'],float(kl[0,CAL_TEMPERATURES.index(.9)])*.1)
    assert result['random_expected_absolute_error']<1e-8


def test_position_seed_is_distinct_from_sampling_and_independent_of_batch_order():
    from contrastive_runtime import per_ticket_seed

    a=position_seed(991823,661,(0,2))
    assert a!=position_seed(991823,661,(1,2))
    assert a!=per_ticket_seed(991823,661,(0,2))
    assert a==position_seed(991823,661,(0,2))


def test_archived_support_offsets_cover_trajectory_without_future_tokens():
    offsets=stratified_offsets(317,16,np.random.default_rng(11))
    assert len(offsets)==len(set(offsets))==16
    assert offsets==sorted(offsets)
    assert 0<=min(offsets)<22 and 297<=max(offsets)<317
    assert stratified_offsets(2,16,np.random.default_rng(11))==[0,1]
