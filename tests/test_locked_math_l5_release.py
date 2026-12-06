from pathlib import Path

import pytest

from formal_discovery import atomic_json, digest
from locked_math_l5_release import checked_release


def test_locked_guard_requires_exact_freeze_and_eligible_original_rows(tmp_path):
    model_rows = [{'source_row_id': f'algebra/test:{q}', 'level': 5} for q in range(256)]
    test = tmp_path / 'test.json'
    plan = tmp_path / 'plan.json'
    provenance = {'parent_formal_split_sha256': 'split'}
    atomic_json(test, {'test': model_rows, 'provenance': provenance})
    atomic_json(plan, {'schema': 'math_l5_locked_turn29_v1', 'locked_manifest_sha256': digest(test),
                       'dataset': {'count': 256, 'parent_formal_split_sha256': 'split'},
                       'contracts': {'randopt': {'test_count': 256}}})
    sha = digest(plan)
    assert checked_release(test, plan, sha, 'randopt')[0] == model_rows
    with pytest.raises(ValueError, match='freeze'):
        checked_release(test, plan, '0' * 64, 'randopt')
    atomic_json(test, {'test': list(reversed(model_rows)), 'provenance': provenance})
    with pytest.raises(ValueError, match='test'):
        checked_release(test, plan, sha, 'randopt')
