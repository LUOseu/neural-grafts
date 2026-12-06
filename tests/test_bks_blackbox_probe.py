import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bks_blackbox_probe import RawLoRARuntime, experiment_arms


def test_matched_arms_retain_same_roster_across_perturbed_temperatures():
    roster = [{'id': n, 'seed': n + 10, 'sigma': .001} for n in range(8)]
    arms = experiment_arms(roster)
    assert [spec['temperature'] for spec in arms.values()] == [.3, .7, 0., .3]
    assert arms['base_t03']['members'] == arms['base_t07']['members'] == [None] * 8
    assert arms['lora_t0']['members'] == arms['lora_t03']['members'] == roster


def test_extending_scored_ballot_preserves_ids_text_and_finish_reason():
    runtime = RawLoRARuntime.__new__(RawLoRARuntime)
    runtime.score = lambda text, item: ('20', True, 1.1)
    completion = SimpleNamespace(text='<think>2*10</think><answer>2*10</answer>', token_ids=(5, 6),
                                 finish_reason='stop', stop_reason=12)
    output = SimpleNamespace(outputs=[completion], prompt_token_ids=[2, 3, 4])
    assert runtime.ballot_row(7, 9, output, {'target': 20}) == {
        'q': 9, 'member': 7, 'answer': '20', 'correct': True, 'reward': 1.1, 'tokens': 2,
        'prompt_tokens': 3, 'text': completion.text, 'token_ids': [5, 6],
        'finish_reason': 'stop', 'stop_reason': 12,
    }
