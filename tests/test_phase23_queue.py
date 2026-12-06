import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phase23_queue import formal_finished, jobs


def test_queue_requires_all_source_arms_and_completion_marker(tmp_path):
    path = tmp_path / 'run_seed2861/serving/summary.json'
    path.parent.mkdir(parents=True)
    log = tmp_path / 'formal_seed2861.log'
    log.write_text('FORMAL_DISCOVERY_DONE\n')
    path.write_text(json.dumps({'completed_arms': list(range(8)), 'missing_arms': []}))
    assert not formal_finished(tmp_path)
    log.write_text('FORMAL_DISCOVERY_DONE\nFORMAL_SERVING_DONE\n')
    path.write_text(json.dumps({'completed_arms': list(range(7)), 'missing_arms': ['corp']}))
    assert not formal_finished(tmp_path)
    path.write_text(json.dumps({'completed_arms': list(range(8)), 'missing_arms': []}))
    assert formal_finished(tmp_path)


def test_followup_uses_an_independent_seed_and_same_countdown_questions(tmp_path):
    source, results = tmp_path / 'frozen', tmp_path / 'results'
    configurations = {name: steps for name, steps, _ in jobs(source, results, tmp_path)}
    first = configurations['qwen7b_countdown_seed2'][0][1]
    mistral = configurations['mistral7b_countdown_seed2861'][0][1]
    gsm = configurations['qwen7b_gsm8k_seed2861'][0][1]
    assert first[first.index('--seed') + 1] == '2'
    assert first[first.index('--split') + 1] == mistral[mistral.index('--split') + 1]
    assert 'phase23_gsm8k_split_seed2861.json' in gsm[gsm.index('--split') + 1]
    assert 'gsm8k' == gsm[gsm.index('--task') + 1]


def test_seed2861_baselines_precede_seed2(tmp_path):
    ordered = [name for name, _, _ in jobs(tmp_path / 'frozen', tmp_path / 'results', tmp_path)]
    assert ordered[:3] == ['adaptive_stopping', 'corp_1x', 'qwen7b_countdown_seed2']
