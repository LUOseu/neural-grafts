import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from formal_discovery import Runtime, check_split


def test_gsm8k_requires_disjoint_prompt_banks():
    def rows(subset, count):
        return [{'messages': [{'role': 'user', 'content': f'{subset} {i}'}], 'ground_truth': '72'}
                for i in range(count)]

    data = {'support': rows('support', 120), 'dev': rows('dev', 64), 'test': rows('test', 256)}
    check_split(data, 120, 'gsm8k')
    data['test'][0] = data['support'][0]
    with pytest.raises(ValueError, match='Duplicate'):
        check_split(data, 120, 'gsm8k')


def test_gsm8k_raw_reward_and_canonical_vote_share_official_handler():
    class Judge:
        def compute_reward(self, text, truth):
            return int(text.endswith(truth))

        def extract_answer_for_voting(self, _):
            return '72'

        def format_answer_for_check(self, answer):
            return f'#### {answer}'

    runtime = object.__new__(Runtime)
    runtime.task = 'gsm8k'
    runtime.handler = Judge()
    assert runtime.score('response #### 70', {'ground_truth': '72'}) == ('72', True, 0.)
