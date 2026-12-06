#!/usr/bin/env python3
"""Same-device MATH Level 5 Dev64 matrix for Turn41 physically merged GRPO."""

import argparse
from pathlib import Path

from turn38_zero_preempt_eval import UUIDS
from turn39_merged_eval import PRIMARY, SECOND, run


def cells(profile, arm):
    if profile != 'turn41' or arm not in ('base', 'last4', 'full'):
        raise ValueError('Require the frozen Turn41 primary MATH arm and profile')
    return [(PRIMARY, 1, True), (PRIMARY, 4, False), (SECOND, 4, False),
            (PRIMARY, 8, False), (SECOND, 8, False), (PRIMARY, 12, False)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('model', 'dev', 'out'):
        parser.add_argument(f'--{field}', type=Path, required=True)
    parser.add_argument('--certificate',type=Path)
    parser.add_argument('--arm', choices=('base', 'last4', 'full'), required=True)
    parser.add_argument('--gpu', type=int, choices=UUIDS, required=True)
    args = parser.parse_args()
    args.exit = None
    args.profile = 'turn41'
    run(args, plan_fn=cells)
