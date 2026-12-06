"""Run just the official full development CAA job on the shared A6000 queue."""

import fcntl
import os
import subprocess

from queue_level5_turn24 import OUT, RELEASE, run_job, state


def main():
    name = 'caa_full64'
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'dispatcher.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / 'summary.json').is_file():
            return
        with (out / 'preflight.log').open('w') as log:
            result = subprocess.run(['bash', str(RELEASE / f'{name}_job.sh'), str(out), '--preflight-only'],
                                    env=os.environ | {'CUDA_VISIBLE_DEVICES': ''}, stdout=log, stderr=log)
        if result.returncode:
            state(out / 'queue_status.json', 'FAILED_ARCHIVE_PREFLIGHT', returncode=result.returncode)
            raise SystemExit(result.returncode)
        # Preserve GPU3 for the separately tracked official RandOpt job.
        run_job(name, [1, 2, 0])


if __name__ == '__main__':
    main()
