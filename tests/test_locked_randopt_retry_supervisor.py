from locked_randopt_retry_supervisor import external_snapshot_oom


def test_restart_eligibility_requires_external_snapshot_oom_and_no_ballots(tmp_path):
    (tmp_path / 'queue_status.json').write_text('{"status":"FAILED"}')
    raw = tmp_path / 'raw_receipts.jsonl'
    raw.touch()
    log = tmp_path / 'worker.log'
    log.write_text('store_base_weights\nCUDA out of memory. Process 599262 has 17.14 GiB memory in use.')
    assert external_snapshot_oom(tmp_path)
    raw.write_text('{"ballot": 1}')
    assert not external_snapshot_oom(tmp_path)
    raw.write_text('')
    log.write_text('store_base_weights\nCUDA out of memory. This process has 47.3 GiB memory in use.')
    assert not external_snapshot_oom(tmp_path)
