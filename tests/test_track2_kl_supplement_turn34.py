from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from track2_kl_supplement_turn34 import paired_effects, schedule_sha


def test_same_question_paired_kl_and_flip_denominator():
    # Plain rows from three questions, columns base KL, rank0 KL, rank8 KL,
    # positions with teacher flip, flips recovered by rank0, and flips recovered by rank8.
    rows = np.array([[.2,.3,.1,3,1,2], [.8,.5,.3,1,0,1], [.5,.4,.2,0,0,0]])
    report = paired_effects(rows,draws=2000)
    for g in ('rank8_vs_base','rank8_vs_rank0'):
        assert report['paired_kl'][g]['delta_nats'] < 0
        assert report['paired_kl'][g]['question_bootstrap_95_nats'][1] < 0
    assert report['teacher_flips']==4
    assert report['recovered']['rank0']['count']==1
    assert report['recovered']['rank8']['count']==3
    assert report['paired_recovery']['rank8_vs_rank0']['delta_pp']==50


def test_no_teacher_flips_report_recovery_as_unidentified():
    r = paired_effects(np.zeros((4,6)),draws=100)
    assert r['recovered']['rank8']['rate_pct'] is None
    assert r['paired_recovery']['rank8_vs_base']['question_bootstrap_95_pp'] is None


def test_schedule_sha_is_order_and_token_sensitive():
    base = [(0,[11,12],[0,2],True),(1,[13],[1],False)]
    assert schedule_sha(base)==schedule_sha(base)
    assert schedule_sha(base)!=schedule_sha(base[::-1])
    assert schedule_sha(base)!=schedule_sha([(0,[11,14],[0,2],True),base[1]])
    with pytest.raises(ValueError):
        paired_effects(np.array([[1.,2.,3.,2,0,3]]),draws=100)
