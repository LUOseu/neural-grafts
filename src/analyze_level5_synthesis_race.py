#!/usr/bin/env python3
"""Recompute MATH L5 dev synthesis contrasts from completed signed receipts."""

import argparse
from pathlib import Path

from blackbox_factorial import paired
from formal_discovery import atomic_json, digest, read_json
from level5_synthesis_race import BASE_K, DEV_SHA, STAGED, decision, phase_two_vote


def apply_gate(retired, first, second):
    if not (len(retired) == len(first) == len(second)):
        raise ValueError('Policy replays must use the same cohort')
    return [a if stop else b for stop, a, b in zip(retired,first,second)]


def quality_difference(candidate, reference):
    if len(candidate) != len(reference):
        raise ValueError('Contrasts require the same cohort')
    return paired(candidate, reference)


def flags(rows, mode='normalized'):
    return [q[mode]['correct'] for q in rows]


def audit(run):
    path = run/'summary.json'
    result = read_json(path)
    protocol = run/'protocol.json'
    if result['status'] != 'COMPLETE' or result['locked_test_opened'] or digest(protocol) != result['protocol_sha256']:
        raise ValueError('Expected a completed dev-only run with verified protocol')
    if read_json(protocol)['dataset_sha256'] != DEV_SHA:
        raise ValueError('Dev split digest differs')
    expected = {f'base_k{k}' for k in BASE_K} | set(STAGED)
    if set(result['arms']) != expected:
        raise ValueError('Incomplete treatment roster')
    raws = {}
    source = {}
    ids = [q['source_row_id'] for q in result['arms']['base_k4']['questions']]
    if len(ids) != 64 or len(set(ids)) != 64:
        raise ValueError('Expected 64 unique dev scores')
    for name, arm in result['arms'].items():
        receipt = run/'arms'/f'{name}.json'
        checksum = digest(receipt)
        if checksum != arm['receipt_sha256']:
            raise ValueError(f'Receipt digest mismatch for {name}')
        raw = read_json(receipt)
        if (raw['rows'] != arm['questions'] or raw['phases'] != arm['phases']
                or [q['source_row_id'] for q in raw['rows']] != ids):
            raise ValueError(f'Quality and timing receipt failed reconciliation for {name}')
        for mode, metric in (('normalized','accuracy_pct'),('strict','strict_accuracy_pct')):
            if 100*sum(flags(raw['rows'],mode))/len(ids) != arm['score'][metric]:
                raise ValueError(f'Wrong recorded winner score for {name}')
        actual = raw['new_tickets'] if name in STAGED else raw['first_wave']
        phase = raw['phases'][-1]
        if (sum(map(len,actual)) != phase['requests'] or
                sum(len(x['token_ids']) for bank in actual for x in bank) != phase['output_tokens']):
            raise ValueError(f'Request/token costs differ from raw receipts for {name}')
        raws[name] = raw
        source[name] = checksum
    head = raws['base_k4']['first_wave']
    base = flags(raws['base_k4']['rows'])
    retired = list(map(decision,head))
    n = len(base)
    naive = flags(raws['naive_rsa']['rows'])
    replay = apply_gate(retired,base,naive)
    resample_suffix = []
    arms = {}
    for name,row in result['arms'].items():
        actual = flags(row['questions'])
        first_uncovered = sum(not q['first_covered'] for q in row['questions'])
        first_uncovered_rescues = sum(q['normalized']['correct'] and not q['first_covered'] for q in row['questions'])
        arms[name] = {'score':row['score'],'gpu_h':row['gpu_h'],'wall_s':row['service_wall_s'],
                      'generation_tokens':row['generated_tokens'],'logical_prompt_tokens':row['logical_prompt_tokens'],
                      'right':sum(actual),'phases':row['phases'],'retired':row['retired'],
                      'novel_coverage':row['novel_coverage_questions'],'initially_uncovered':first_uncovered,
                      'initially_uncovered_winners':first_uncovered_rescues}
        if name in STAGED:
            for q,(first,tail) in enumerate(zip(head,raws[name]['new_tickets'])):
                if bool(tail) != (name == 'naive_rsa' or not retired[q]) or len(tail) not in (0,4):
                    raise ValueError(f'{name} emitted incorrect number of tickets after frozen gate')
                if name == 'gated_resample':
                    winner,_ = phase_two_vote(first,tail,use_union=False)
                    resample_suffix.append(bool(winner) and any(r['answer']==winner and r['correct'] for r in (*first,*tail)))
    return {'status':'COMPLETE','protocol_sha256':result['protocol_sha256'],'summary_sha256':digest(path),
            'receipt_sha256':source,'device':result['device'],'n':n,'arms':arms,'comparisons':result['comparisons'],
            'screen_passed_pending_timing_repeat':result['screen_passed_pending_timing_repeat'],
            'gate':{'retired':sum(retired),'retired_correct':sum(a and b for a,b in zip(retired,base)),
                    'naive_rescues_on_retired':sum(a and not b and c for a,b,c in zip(retired,base,naive)),
                    'naive_losses_on_retired':sum(a and b and not c for a,b,c in zip(retired,base,naive))},
            'quality_only_replays':{
                'cag_vs_naive_with_same_gate':quality_difference(flags(raws['cag_synth']['rows']),replay),
                'cag_vs_resample_suffix_only':quality_difference(flags(raws['cag_synth']['rows']),resample_suffix),
                'compact_vs_resample_suffix_only':quality_difference(flags(raws['compact_verify']['rows']),resample_suffix)}}


def markdown(report):
    rows = ['# MATH Level 5 开发集 · 3090 综合与重采样', '',
            '同一卡、同一冻结 Qwen 基模与 vLLM。共 64 道开发题。独立 Base 使用各自真实批量请求。两阶段方法计入共同实测的首四票和各自实测第二波。',
            '基座热身和金标判分另记。每波内启用前缀缓存，波间重置以隔离共享首波与各臂。表中 GPU-h 是单次实测，没有重复计时区间。',
            '', '| 方法 | 规范化准确率 | Strict 准确率 | 已生成候选覆盖 | GPU-h | 生成 token | 二波请求 |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for name,x in report['arms'].items():
        secondary = x['phases'][-1]['requests'] if name in STAGED else '—'
        rows.append(f"| {name} | {x['score']['accuracy_pct']:.2f}% | {x['score']['strict_accuracy_pct']:.2f}% | "
                    f"{x['score']['coverage_pct']:.2f}% | {x['gpu_h']:.5f} | {x['generation_tokens']:,} | {secondary} |")
    rows += ['', '| 方法 | Δ vs K12 [95% CI] | GPU-h 节省 vs K12 | Δ vs K20 [95% CI] | GPU-h 节省 vs K20 |',
             '|---|---:|---:|---:|---:|']
    for name in STAGED:
        cells = []
        for target in ('base_k12','base_k20'):
            x = report['comparisons'][name][target]
            a,b = x['paired_bootstrap_95_pp']
            cells += [f"{x['accuracy_delta_pp']:+.2f} [{a:+.2f},{b:+.2f}] pp",f"{100*x['wall_saving']:+.1f}%"]
        rows.append(f"| {name} | "+" | ".join(cells)+" |")
    gate = report['gate']
    rows += ['',f"首四票有效规范化 4/4 早退 {gate['retired']}/64 题，其中答对 {gate['retired_correct']} 题。"
             f"全量草稿综合在该组救 {gate['naive_rescues_on_retired']}、损 {gate['naive_losses_on_retired']}。",
             '', '以下为同门控离线质量对照，耗时沿用实际实施的各方法账本。']
    for name,x in report['quality_only_replays'].items():
        a,b = x['paired_bootstrap_95_pp']
        rows.append(f"- {name} 为 {x['accuracy_delta_pp']:+.2f} pp [{a:+.2f},{b:+.2f}]，救 {x['rescued']}、损 {x['lost']}。")
    eligible = report['screen_passed_pending_timing_repeat']
    rows += ['', '全文合成每稿限 700 tokens，短稿验证每稿限 192 tokens。Naive-RSA 是全题四稿单轮综合消融。'
             '第二波全部弃权时沿用首波答案。实测前缀缓存计数保留原生语义，可能计入重新调度的 KV 命中。'
             '逻辑输入 token 与实际墙钟单列。']
    rows += ['', '进入同卡重复计时候选为 ' + ('、'.join(eligible) if eligible else '零个') + '。锁定集保持封存。',
             '', '原始逐题回执、路由及生成流水见 [race](race/summary.json)。']
    return '\n'.join(rows)+'\n'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('race',type=Path)
    args = p.parse_args()
    report = audit(args.race)
    atomic_json(args.race.parent/'analysis.json',report)
    (args.race.parent/'analysis.md').write_text(markdown(report))


if __name__ == '__main__':
    main()
