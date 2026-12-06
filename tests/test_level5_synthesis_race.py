from pathlib import Path

import pytest

from level5_synthesis_race import (
    dev_questions, decision, representatives, synthesis_prompt, phase_two_vote
)


def ticket(answer, text='', slot=0):
    return {'answer':answer,'text':text or str(answer),'slot':slot,'token_ids':[]}


def test_frozen_dev_check_is_a_pre_read_boundary(tmp_path):
    counterfeit = tmp_path/'math_l5_dev64.json'
    counterfeit.write_text('not JSON')
    with pytest.raises(ValueError, match='frozen dev64 digest'):
        dev_questions(counterfeit)
    assert len(dev_questions(Path(__file__).parents[1]/'math_l5_dev64.json')) == 64


def test_unanimity_requires_four_valid_canonical_votes():
    assert decision([ticket('value:4')]*4)
    assert not decision([ticket('')]*4)
    assert not decision([ticket('value:4')]*3+[ticket('')])
    assert not decision([ticket('value:4')]*3+[ticket('value:5')])
    with pytest.raises(ValueError, match='exactly four'):
        decision([ticket('value:4')]*3)


def test_balanced_drafts_have_no_repeated_answer():
    rows = [ticket('A','first',0), ticket('A','echo',1), ticket('B','alternative',2), ticket('', 'unfinished',3)]
    assert representatives(rows, 'naive_rsa', 1) == rows
    assert {r['text'] for r in representatives(rows,'cag_synth',1)} == {'first','alternative'}
    prompt = synthesis_prompt('What is 2+2?', ['unique draft A','unique draft B'], compact=False)
    assert prompt.count('unique draft') == 2
    assert 'unique draft A' in prompt and r'\boxed{' in prompt


def test_synthesis_selects_second_wave_and_retains_liveness_on_abstention():
    head = [ticket('A')]*3+[ticket('B')]
    assert phase_two_vote(head,[ticket('C'),ticket('C'),ticket('B')],use_union=False)[0] == 'C'
    assert phase_two_vote(head,[ticket(''),ticket('')],use_union=False)[0] == 'A'
    assert phase_two_vote(head,[ticket('C'),ticket('C'),ticket('B')],use_union=True)[0] == 'A'


def test_synthesis_mechanism_comparison_keeps_gated_outcome():
    from analyze_level5_synthesis_race import apply_gate, quality_difference
    assert apply_gate([True,False,False], [False,True,True], [True,True,False]) == [False,True,False]
    record = quality_difference([True,False,True], [False,True,True])
    assert record['rescued'] == record['lost'] == 1
    with pytest.raises(ValueError, match='same cohort'):
        apply_gate([True], [True,True], [False])


def test_warmup_uses_native_pretokenized_prompt_record():
    from level5_synthesis_race import prompt_record
    assert prompt_record([17,19]) == {'prompt_token_ids':[17,19]}
