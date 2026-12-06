#!/usr/bin/env python3
"""Use the identical native Countdown eval kernel for Qwen Last8."""

import turn40_countdown_eval as native


def register_last8():
    layers=list(range(20,28))
    if native.DEPTH.setdefault('last8',layers)!=layers:
        raise ValueError('Unexpected registered Last8 layer scope')


if __name__=='__main__':
    register_last8()
    native.main()
