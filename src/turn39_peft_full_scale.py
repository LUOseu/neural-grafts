#!/usr/bin/env python3
"""Choose a narrow-band support-only scale for the immutable Turn38 full PEFT."""

import argparse
from pathlib import Path

import turn38_depth_scale as inherited

TARGET = (.007,.012)
GRID = (.1875,.25,.3125,.375,.4375,1.)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('fit','bank','model','peft-source','peft-receipt','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--gpu-uuid',required=True)
    inherited.KL_WINDOW = TARGET
    inherited.SCALES = GRID
    inherited.run(cli.parse_args())
