#!/usr/bin/env python3
"""Check Track B token ancestry, development-only identity, scoring and wall ledger."""

import argparse
from collections import Counter
import math
from pathlib import Path

from blackbox_factorial import paired
from formal_discovery import atomic_json, digest, read_json
from level5_gated_fork_turn35 import ARMS, MAX_NEW_TOKENS
from level5_synthesis_race import DEV_SHA, decision, plurality

FIELDS = ('entropy_trace_fp32','certainty_trace_fp32','chosen_raw_logprob_trace_fp32','raw_top_token_ids')


def check_ticket(row, parents):
    token_ids = row['token_ids']
    inherited = row['inherited_token_ids']
    if any(len(row[k]) != len(token_ids) for k in FIELDS):
        raise ValueError('Telemetry must be aligned with newly decoded token IDs')
    if len(token_ids)+len(inherited) > MAX_NEW_TOKENS:
        raise ValueError('Combined continuation exceeded the original single-ballot budget')
    if row['fork_at'] is None:
        if inherited or row['parent_slot'] is not None:
            raise ValueError('A fresh resample has no continuation ancestry')
        return
    j = row['fork_at']
    source = parents[row['parent_slot']]
    if (len(inherited) != j+1 or inherited[:-1] != source['token_ids'][:j]
            or inherited[-1] == source['token_ids'][j]
            or row['prompt_token_ids'] != source['prompt_token_ids']+inherited):
        raise ValueError('Fork token ancestry differs from its parent prompt and branch point')


def audit(run):
    summary = read_json(run/'summary.json')
    protocol = read_json(run/'protocol.json')
    if (summary['status'] != 'COMPLETE' or protocol['dev_sha256'] != DEV_SHA or protocol['locked_loaded']
            or set(summary['arms']) != set(ARMS)
            or digest(run/'protocol.json') != summary['protocol_sha256']
            or digest(run/'smoke.json') != summary['smoke_sha256']):
        raise ValueError('Invalid or partial development run')
    reference_order = None
    outcomes = {}
    resample_depth = None
    for arm in ARMS:
        result = summary['arms'][arm]
        receipt = run/'arms'/f'{arm}.json'
        if digest(receipt) != result['receipt_sha256']:
            raise ValueError('Arm receipt integrity failure')
        r = read_json(receipt)
        if r['arm']!=arm or any(len(r[key]) != 64 for key in ('first','second','outcomes')):
            raise ValueError('Expected all 64 frozen dev questions in every arm')
        order = [row['source_row_id'] for row in r['outcomes']]
        reference_order = order if reference_order is None else reference_order
        if order != reference_order or len(set(order)) != 64:
            raise ValueError('Frozen paired question order changed')
        route_count = Counter()
        for q,(head,tail,record) in enumerate(zip(r['first'],r['second'],r['outcomes'])):
            if [t['slot'] for t in head] != list(range(12 if arm == 'base_k12' else 4)):
                raise ValueError('Invalid initial slot bank')
            expected = [] if arm=='base_k12' or decision(head) else list(range(4,12))
            if [t['slot'] for t in tail] != expected or any(t['q']!=q for t in (*head,*tail)):
                raise ValueError('A second wave violated frozen routing or slot budget')
            parents = {t['slot']:t for t in head}
            for row in (*head,*tail):
                check_ticket(row,parents)
            if len({tuple(t['prompt_token_ids']) for t in tail if t['fork_at'] is not None}) != sum(
                    t['fork_at'] is not None for t in tail):
                raise ValueError('Repeated alternatives were charged as distinct forks')
            winner = plurality([*head,*tail])
            if winner != record['winner'] or (
                    any(t['answer']==winner and t['correct'] for t in (*head,*tail)) != record['correct']):
                raise ValueError('Recorded winning answer is inconsistent with the ticket bank')
            route_count.update(len(t['inherited_token_ids']) for t in tail)
        flags = [o['correct'] for o in r['outcomes']]
        if flags != result['winner_flags'] or 100*sum(flags)/64 != result['acc']:
            raise ValueError('Score mismatch')
        generated = sum(len(t['token_ids']) for group in (*r['first'],*r['second']) for t in group)
        if generated != result['generated_tokens'] or not math.isclose(r['wall_s']/3600,result['gpu_h']):
            raise ValueError('Archived token count or GPU-h disagrees with execution receipt')
        outcomes[arm] = dict(result, forced_length_counts=dict(route_count))
        if arm=='gated_resample':
            prefix_flags = []
            prefix_cover = 0
            for first,tail in zip(r['first'],r['second']):
                ballot = [*first,*tail[:4]]
                win = plurality(ballot)
                prefix_flags.append(any(t['answer']==win and t['correct'] for t in ballot))
                prefix_cover += any(t['correct'] for t in ballot)
            resample_depth = {'prefix_4plus4_acc':100*sum(prefix_flags)/64,
                              'prefix_4plus4_cov':100*prefix_cover/64,
                              'full_4plus8_minus_prefix_4plus4':paired(flags,prefix_flags)}
    return {'state':'COMPLETE','source_sha256':digest(run/'summary.json'),'protocol_sha256':summary['protocol_sha256'],
            'smoke_sha256':summary['smoke_sha256'],'arms':outcomes,'comparisons':summary['comparisons'],'resample_depth_replay':resample_depth}


def render(d):
    text = ['# MATH L5 dev64 · 门控 4+8', '',
            '所有臂同一张 3090、同一 vLLM V0、同一解码温度与单票上限。每臂从干净缓存起跑，首波和第二波之间保留 APC。'
            '墙钟包含运行时遥测和答案规范化，模型加载、离线判分及回执写入单列。', '',
            '| 方法 | 规范化准确率 | 覆盖率 | 首波未覆盖题的新候选 / 新赢家 | 生成 token | 续写请求 / 真分叉 | GPU-h |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for arm,a in d['arms'].items():
        second = a['second_phase']
        offers = second['requests'] if second else 0
        novel = (f"{a['novel_candidates']}/{a['novel_winners']}（{a['first_uncovered']} 题）"
                 if second else '—')
        text.append(f"| {arm} | {a['acc']:.2f}% | {a['coverage']:.2f}% | {novel} | {a['generated_tokens']:,} | "
                    f"{offers}/{a['real_forks']} | {a['gpu_h']:.5f} |")
    text += ['', '| 方法 | 对照 | 精度差及配对 95% CI | GPU-h 降幅 |',
             '|---|---|---:|---:|']
    for arm,compares in d['comparisons'].items():
        for base,r in compares.items():
            lo,hi=r['paired_bootstrap_95_pp']
            text.append(f"| {arm} | {base} | {r['accuracy_delta_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}] pp | "
                        f"{100*r['relative_wall_saving']:+.1f}% |")
    depth = d['resample_depth_replay']
    delta = depth['full_4plus8_minus_prefix_4plus4']
    text += ['', f"同一重采样票箱截为 4+4 时，准确率 {depth['prefix_4plus4_acc']:.2f}%，"
             f"覆盖 {depth['prefix_4plus4_cov']:.2f}%。补齐到 4+8 后救 {delta['rescued']}、损 {delta['lost']}。"
             '这是票箱截断复算，独立 4+4 墙钟另行测量。']
    text += ['', '分叉保留的种子 token 已从种子生成账计费。替代 token 经请求预填充，不计作新采样 token。'
             '原生缓存命中计数同时包含公共 prompt 匹配，节省以同卡实测墙钟为准。'
             '每臂为单次计时。', '', '逐票结果见 [原始汇总](race/summary.json)。']
    return '\n'.join(text)+'\n'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('race',type=Path)
    args = p.parse_args()
    record = audit(args.race)
    atomic_json(args.race.parent/'analysis.json',record)
    (args.race.parent/'analysis.md').write_text(render(record))


if __name__=='__main__':
    main()
