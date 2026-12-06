#!/usr/bin/env python3
"""One rank64 sensitivity at the support-selected and guard-passing rank32 recipe."""

import os
from pathlib import Path

from formal_discovery import digest, read_json
import train_turn38_exit_ln_dpo as runner


def main():
    source = Path(os.environ['THRIFT_TURN38_MATCHED_RANK32_DIR'])
    primary = read_json(source / 'summary.json')
    guard = read_json(source / 'support_guard.json')
    if (primary['status'] != 'COMPLETE' or primary['rank'] != 32 or primary['untrained_fallback']
            or not guard.get('passed') or guard['subjects']['training_summary_sha256'] != digest(source / 'summary.json')):
        raise ValueError('Rank64 matched recipe needs a viable rank32 checkpoint sealed before dev')
    chosen = primary['selected']
    runner.LRS = (chosen['lr'],)
    runner.MAX_PILOT_EPOCHS = chosen['epochs']
    original_selector = runner.choose_checkpoint
    runner.choose_checkpoint = lambda candidates, baseline: original_selector(
        [c for c in candidates if c['epochs'] == chosen['epochs']], baseline)
    print({'matched_rank32_summary_sha256': digest(source / 'summary.json'),
           'matched_rank32_guard_sha256': digest(source / 'support_guard.json'),
           'matched_lr': chosen['lr'], 'matched_epochs': chosen['epochs'],
           'scope': 'Rank only sensitivity with shared support selection and guard, no extra search.'}, flush=True)
    runner.main()


if __name__ == '__main__':
    main()
