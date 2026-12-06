#!/usr/bin/env python3
"""Isolated support-only lower-LR repair when the frozen grid misses its KL target."""

import os
from pathlib import Path

from formal_discovery import digest, read_json
from turn38_ln_dpo import KL_TARGET
import train_turn38_exit_ln_dpo as runner


def main():
    primary = Path(os.environ['THRIFT_TURN38_PRIMARY_DIR'])
    archive = read_json(primary / 'pilot.json')
    summary = read_json(primary / 'summary.json')
    baseline = archive['baseline']['q_macro_loss']
    if summary['status'] != 'COMPLETE' or len(archive['candidates']) != 9:
        raise ValueError('The original nine-cell support-only grid must finish first')
    if any(KL_TARGET[0] <= r['kl'] <= KL_TARGET[1] and r['loss'] < baseline for r in archive['candidates']):
        raise ValueError('The original grid contains an eligible within-target support checkpoint')
    source = {'primary_pilot_sha256': digest(primary / 'pilot.json'),
              'primary_summary_sha256': digest(primary / 'summary.json'),
              'reason': 'Support-only lower LR after the frozen grid produced no improving candidate inside the preferred KL range',
              'next_learning_rate': .00025, 'next_max_epochs': 2, 'dev_metrics_used': False,
              'refinement_recipe_sha256': digest(__file__)}
    runner.LRS = (.00025,)
    runner.MAX_PILOT_EPOCHS = 2
    # The caller writes the prerequisite receipt before running on GPU.
    print('ADAPTIVE_SUPPORT_REPAIR', source, flush=True)
    runner.main()


if __name__ == '__main__':
    main()
