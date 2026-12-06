"""Recover the locked RandOpt arm after an externally caused startup OOM."""

import argparse
from datetime import datetime, timezone
import fcntl
from pathlib import Path
import re
import subprocess
import sys

from formal_discovery import atomic_json, digest, read_json


def external_snapshot_oom(out):
    status, raw, log = (out / name for name in ('queue_status.json', 'raw_receipts.jsonl', 'worker.log'))
    if (not status.is_file() or read_json(status).get('status') != 'FAILED'
            or not raw.is_file() or raw.stat().st_size or not log.is_file()
            or (out / 'summary.json').exists()):
        return False
    trace = log.read_text(errors='replace')
    return ('store_base_weights' in trace and 'CUDA out of memory' in trace
            and re.search(r'\bProcess \d+ has [\d.]+ (?:GiB|MiB|KiB) memory in use', trace) is not None)


def run(out, dispatcher, expected_freeze, max_starts):
    watch = out.parent / f'{out.name}_recovery'
    watch.mkdir(exist_ok=True)
    with (watch / 'supervisor.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        archived = []
        for _ in range(max_starts):
            if not external_snapshot_oom(out):
                break
            stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            archive = out.with_name(f'{out.name}_external_snapshot_oom_{stamp}')
            out.rename(archive)
            archived.append(archive.name)
            out.mkdir()
            (out / 'prior_attempt.txt').write_text(f'{archive.name}\n')
            atomic_json(watch / 'status.json', {'status': 'DISPATCHING', 'archived': archived,
                'dispatcher_sha256': digest(dispatcher), 'freeze_sha256': expected_freeze,
                'maximum_starts': max_starts, 'started': len(archived)})
            with (out / 'dispatch.log').open('w') as log:
                subprocess.run([sys.executable, '-u', str(dispatcher), 'randopt',
                                '--expected-freeze-sha256', expected_freeze],
                               cwd=dispatcher.parent, stdout=log, stderr=log)
        if (out / 'summary.json').is_file():
            state = 'COMPLETE'
        else:
            state = 'RETRY_LIMIT' if external_snapshot_oom(out) else 'REVIEW_OUTCOME'
        atomic_json(watch / 'status.json', {'status': state, 'archived': archived,
                   'maximum_starts': max_starts, 'started': len(archived)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--dispatcher', type=Path, required=True)
    parser.add_argument('--expected-freeze-sha256', required=True)
    parser.add_argument('--max-starts', type=int, default=3)
    args = parser.parse_args()
    run(args.out, args.dispatcher, args.expected_freeze_sha256, args.max_starts)


if __name__ == '__main__':
    main()
