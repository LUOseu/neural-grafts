from collections import Counter
from pathlib import Path

from formal_discovery import read_json
from math_formal_split import counts_for_panel, pick_panels


def test_panel_counts_balance_levels_and_subjects():
    subjects = tuple('abcdefg')
    for n, expected_levels in ((120, (40, 40, 40)), (64, (22, 21, 21)), (256, (86, 85, 85))):
        quotas = counts_for_panel(n, subjects)
        assert len(quotas) == 21
        assert tuple(sum(v for (level, _), v in quotas.items() if level == l) for l in (3, 4, 5)) == expected_levels
        marginal = [sum(v for (_, subject), v in quotas.items() if subject == s) for s in subjects]
        assert max(marginal) - min(marginal) <= 1


def test_freeze_is_stable_and_reserves_old_pilot_and_cross_source_duplicates():
    subjects = tuple('ab')
    def records(partition):
        return [
            {'problem': f'{partition} {level} {subject} {index}', 'solution': r'\boxed{2}',
             'level': level, 'subject': subject, 'source_row_id': f'{subject}/{partition}:{level}-{index}'}
            for level in (3, 4, 5) for subject in subjects for index in range(20)
        ]
    train, test = (records(partition) for partition in ('train', 'test'))
    train[0]['problem'] = 'shared problem'
    test[0]['problem'] = 'shared   problem'
    original_pilot = [{'problem': train[4]['problem']}]
    goals = {'support': 24, 'dev': 12, 'test': 18}
    panels, stats = pick_panels(train, test, original_pilot, subjects, 2846, goals)
    assert panels == pick_panels(train, test, original_pilot, subjects, 2846, goals)[0]
    assert {panel: len(rows) for panel, rows in panels.items()} == goals
    assert stats['cross_source_duplicate_keys'] == 1
    chosen = [r for rows in panels.values() for r in rows]
    assert 'shared problem' not in {r['problem'] for r in chosen}
    assert original_pilot[0]['problem'] not in {r['problem'] for r in chosen}
    assert len({r['problem'] for r in chosen}) == sum(goals.values())
    assert all('/train:' in r['source_row_id'] for p in ('support', 'dev') for r in panels[p])
    assert all('/test:' in r['source_row_id'] for r in panels['test'])


def test_reject_pilot_multiple_choice_but_keep_ordinary_subquestions():
    from math_pilot_data import has_embedded_choices

    pilot = read_json(Path(__file__).resolve().parents[1]/'math_l345_dev64.json')
    assert all(has_embedded_choices(pilot['dev'][q]['problem']) for q in (9, 25))
    assert not has_embedded_choices(r'(a) derive these limits. (b) prove that they exist. (c) discuss.')
    assert not has_embedded_choices(r'Let (A), (B), and (C) denote three matrices. Find their determinants.')
