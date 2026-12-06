"""Fail-closed inputs for the official locked MATH L5 entry points."""

from formal_discovery import digest, read_json


def checked_release(test, plan, expected, track, *, support=None):
    if not expected or digest(plan) != expected:
        raise ValueError('Locked freeze hash verification failed')
    release = read_json(plan)
    if release['schema'] != 'math_l5_locked_turn29_v1' or release['locked_manifest_sha256'] != digest(test):
        raise ValueError('Locked test export differs from its authorized freeze')
    data = read_json(test)
    rows = data['test']
    ids = [row['source_row_id'] for row in rows]
    contract = release['contracts'][track]
    if (set(data) != {'test', 'provenance'} or len(rows) != 256 or len(set(ids)) != 256
            or contract['test_count'] != 256 or release['dataset']['count'] != 256
            or data['provenance']['parent_formal_split_sha256'] != release['dataset']['parent_formal_split_sha256']
            or any(row['level'] != 5 or '/test:' not in row['source_row_id'] for row in rows)):
        raise ValueError('Invalid frozen MATH L5 test membership or scope')
    if support is not None and digest(support) != release['support_manifest_sha256']:
        raise ValueError('Support input differs from its authorized freeze')
    return rows, contract
