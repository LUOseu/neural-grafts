"""Dispatch the optional CISC dev probe after the CAA lane releases its lease."""

from pathlib import Path
import sys
import time

BASE = Path.home() / "thrift_method_sprint"
RELEASE = BASE / "level5_turn24"
sys.path.insert(0, str(RELEASE))

from queue_level5_turn24 import OUT, run_job, state
from formal_discovery import read_json


def main():
    status_file = OUT / "cisc" / "handoff_status.json"
    caa = OUT / "caa" / "queue_status.json"
    terminal = {"COMPLETE", "FAILED", "BLOCKED_PREFLIGHT", "INSPECT_RECEIPT", "FAILED_ARCHIVE_PREFLIGHT"}
    state(status_file, "WAITING_FOR_CAA")
    while not caa.exists() or read_json(caa)["status"] not in terminal:
        time.sleep(30)
    state(status_file, "HANDOFF", caa_status=read_json(caa)["status"])
    run_job("cisc", [3, 1, 2, 0])
    state(status_file, "FINISHED", cisc_status=read_json(OUT / "cisc" / "queue_status.json")["status"])


if __name__ == "__main__":
    main()
