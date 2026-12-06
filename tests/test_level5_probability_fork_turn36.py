import math
from pathlib import Path

from level5_probability_fork_turn36 import (
    certainty_tie_winner, panel_questions, probability_positions, probability_jobs, seed_q
)


def parent(slot=0):
    n = 80
    ids = [7]*n
    entropy = [0.]*n
    top = [[7, 9, 11, 13] for _ in ids]
    logs = [[math.log(x) for x in (.9,.04,.03,.02)] for _ in ids]
    entropy[17],entropy[18],entropy[20],entropy[30]=5.,4.,3.,10.
    for j in (17,18,20,30):
        logs[j] = [math.log(x) for x in (.7,.10,.06,.04)]
    return {'slot':slot,'token_ids':ids,'pre_boxed_step':50,'entropy_trace_fp32':entropy,
            'raw_top_token_ids':top,'raw_top_logprobs_fp32':logs}


def test_raw_floor_excludes_illegal_and_sampled_tokens_and_after_window():
    p = probability_positions(parent(), {9}, 100)
    assert list(p) == [17,18,20]
    assert [tok for tok,_ in p[17]] == [11]
    assert all(logp >= math.log(.05) for options in p.values() for _,logp in options)


def test_order_only_comparison_keeps_per_parent_capacity_and_slots():
    parents = [parent(i) for i in range(4)]
    for p in parents:
        p['raw_top_logprobs_fp32'][20] = [math.log(x) for x in (.9,.04,.03,.02)]
    e = probability_jobs(122,[101],parents,{9},100,'entropy')
    r = probability_jobs(122,[101],parents,{9},100,'random')
    assert len(e) == len(r) == 12
    assert [j['fork_at'] is None for j in e] == [j['fork_at'] is None for j in r]
    assert [j['slot'] for j in e] == list(range(4,16))
    assert {j['fork_at'] for j in e if j['fork_at'] is not None} == {17,18}
    assert all(j['max_tokens']+len(j['inherited'])==2048 for j in e+r)


def test_certainty_only_resolves_plurality_ties():
    row = lambda answer, certainty: {'answer':answer,'pre_boxed_self_certainty':certainty}
    assert certainty_tie_winner([row('A',1),row('B',2)]) == 'B'
    assert certainty_tie_winner([row('A',1),row('A',None),row('B',3)]) == 'A'
    assert certainty_tie_winner([row('A',None),row('B',None)]) == 'A'
    assert certainty_tie_winner([row('A',2),row('B',2)]) == 'A'


def test_only_known_support_and_dev_and_dev_seed_compatibility():
    here = Path(__file__).parents[1]
    d = panel_questions(here/'math_l5_support120.json',here/'math_l5_dev64.json')
    assert len(d)==184 and d[132]['source_row_id']=='prealgebra/train:1141'
    assert seed_q(132)==12
    assert len({seed_q(q) for q in range(184)})==184
