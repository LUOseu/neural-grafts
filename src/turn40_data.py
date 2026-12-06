#!/usr/bin/env python3
"""Frozen isolated math panels and exact binary RLVR reward."""

import importlib.util
import json
from pathlib import Path

from formal_discovery import digest,read_json
from math_pilot_data import boxed_answer,normalized_grade
from turn37_data import DEV_SHA, SUPPORT_SHA

COUNTDOWN_OFFICIAL_SHA='bd643eec8ee1b1e0033933da2ced8ebfc83e7a78895945172094b7b49ac3caaf'
COUNTDOWN_SYSTEM = ("You are a helpful assistant. You first think about the reasoning process "
                    "in your mind and then provide the user with the answer.")
COUNTDOWN_USER = ("Using the numbers {numbers}, create an equation that equals {target}. "
                  "You can use basic arithmetic operations (+, -, *, /) and each number can only be used once. "
                  "Show your work in <think> </think> tags. "
                  "And return the final answer in <answer> </answer> tags, for example <answer> (1 + 2) / 3 </answer>.")
COUNTDOWN_SUPPORT_SHA='b6412cadd70b3e704d9e3c1172b1fb1f6a7e3abc67b0c85fdc20d71ad17419c9'


def project_countdown(path):
    """Legacy source boundary utility. Stop at the test header without decoding it."""
    pre=[]
    with Path(path).open() as f:
        for line in f:
            if line.startswith('  "test":'):
                break
            pre.append(line)
        else:
            raise ValueError('Expected the test boundary after support and dev')
    value=json.loads(''.join(pre).rstrip().removesuffix(',')+'\n}')
    if set(value)!={'support','dev'}:
        raise ValueError('A projected split must have only support and dev')
    return value


def load_panel(path,expected_sha,task,group='support'):
    if group not in ('support','dev') or task not in ('math','countdown'):
        raise ValueError('Unknown isolated panel')
    if digest(path)!=expected_sha:
        raise ValueError('Frozen panel digest mismatch')
    if task=='math' and expected_sha!=({'support':SUPPORT_SHA,'dev':DEV_SHA}[group]):
        raise ValueError('Expected the frozen MATH Level 5 panel')
    if task=='countdown' and group=='support' and expected_sha!=COUNTDOWN_SUPPORT_SHA:
        raise ValueError('Expected the exact isolated Countdown support bank')
    d=read_json(path)
    if group not in d or {'test','locked','heldout'} & set(d) or ({'support','dev'}-{group}) & set(d):
        raise ValueError('A training process may only receive the isolated requested panel')
    q=d[group]
    if len(q)!=(120 if group=='support' else 64) or len({x['source_row_id'] for x in q})!=len(q):
        raise ValueError('Frozen panel size or unique question IDs changed')
    if task=='math' and any(x['level']!=5 or not x['messages'] for x in q):
        raise ValueError('Unexpected frozen math task')
    return q


def make_prompt(row):
    if 'messages' in row:
        return row['messages']
    return [{'role':'system','content':COUNTDOWN_SYSTEM},
            {'role':'user','content':COUNTDOWN_USER.format(numbers=row['numbers'],target=row['target'])}]


def build_reward(task,archive=None,official=None):
    if task=='math':
        def math_reward(text,row,finish_reason):
            if finish_reason not in ('stop','eos'):
                return 0
            return int(normalized_grade(boxed_answer(text),row)['normalized_correct'])
        return math_reward
    if task!='countdown':
        raise ValueError('An exact reward function is required')
    path=Path(official) if official else Path(__file__).with_name('turn40_official_countdown_reward.py')
    if digest(path)!=COUNTDOWN_OFFICIAL_SHA:
        raise ValueError('The unmodified author Countdown reward source changed')
    spec=importlib.util.spec_from_file_location('turn40_verified_countdown_reward',path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    def countdown_reward(text,row,finish_reason):
        return int(finish_reason in ('stop','eos') and bool(mod.is_answer_correct(text,row)))
    return countdown_reward
