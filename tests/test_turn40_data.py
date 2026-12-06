from turn40_data import build_reward,project_countdown

def test_cutoff_reward_zero_even_if_box_is_correct():
    reward=build_reward('math')
    row={'problem':'What is 2+2?', 'ground_truth':'4'}
    assert reward(r'Thus \boxed{4}.',row,'length')==0
    assert reward(r'Thus \boxed{4}.',row,'stop')==1
    assert reward(r'Thus \boxed{5}.',row,'stop')==0


def test_countdown_reader_stops_before_locked_payload(tmp_path):
    p=tmp_path/'split.json'
    p.write_text('{\n  "support": [],\n  "dev": [],\n  "test": THIS IS NOT JSON\n')
    assert project_countdown(p)=={'support':[],'dev':[]}
