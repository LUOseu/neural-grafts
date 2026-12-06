#!/usr/bin/env python3
"""Recompute the four campaign lines from synchronized, complete ballot receipts."""

import argparse
from datetime import datetime
import fcntl
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

from blackbox_archive import ballot_matrix
from formal_discovery import atomic_json, digest, read_json
from locked_countdown_verdict import contrast, read_grid, read_serving, summarize as locked_verdict
from phase3_two_wave import TrialConfig, gate
from weighted_vote_replay import canonical_groups, vote


ROOT = Path(__file__).resolve().parent / 'gpu_runs'
MIGRATION_ARMS = ('static', 'adaptive')
MIGRATION_SIZES = (10, 20)
K50_POLICIES = ('ac_beta', 'esc')


def optional(path):
    return read_json(path) if path.is_file() else None


def rescue_summary(rows, zero_hit, redraw_wins):
    if [row['q'] for row in rows] != list(range(len(rows))):
        raise ValueError('Rescue requires the complete ordered benchmark panel')
    if not zero_hit or not redraw_wins <= set(zero_hit):
        raise ValueError('Redraw and method require the same nonempty zero-hit subset')
    wins = [q for q in zero_hit if rows[q]['correct']]
    hits = [q for q in zero_hit if rows[q]['full_answer_coverage']]
    if not set(wins) <= set(hits):
        raise ValueError('A rescued winner must appear on at least one ballot')
    return {'base_k50_zero_hit_questions': len(zero_hit), 'winner_qids': wins, 'any_correct_qids': hits,
            'winner_rescue_pct': 100 * len(wins) / len(zero_hit),
            'against_redraw_k50': contrast([q in wins for q in zero_hit], [q in redraw_wins for q in zero_hit])}


def optional_measurement(path, base_wins):
    if not path.is_file():
        return None
    record = read_serving(path)
    return record | {'versus_base_k50': contrast(record['winner_correct'], base_wins)}


def phase_state(root):
    queue = optional(root / 'status.json') or {}
    stopping = root / 'source_phase2/stopping'
    completed = []
    for policy in K50_POLICIES:
        path = stopping / f'online_k50_{policy}.json'
        receipt = optional(path)
        if not receipt:
            continue
        rows = receipt['online']['questions']
        if receipt['k'] != 50 or [row['q'] for row in rows] != list(range(256)):
            raise ValueError(f'K50 phase receipt is incomplete: {path}')
        completed.append({'policy': policy, 'receipt_sha256': digest(path),
                          **{field: receipt['online'][field] for field in
                             ('accuracy_pct', 'full_accuracy_pct', 'mean_calls', 'allocated_gpu_s')}})
    return {'stage': queue.get('stage'), 'current': queue.get('current'), 'jobs': queue.get('jobs', {}),
            'online_k50_completed': completed, 'queue_updated_utc': queue.get('time')}


def phase_probe():
    payload = """
    cd "$HOME/thrift_scale7b_phase23/results" || exit
    date -Iseconds
    ps -eo pid,ppid,etime,time,%cpu,args | awk '$6 ~ /python$/ && $8 ~ /phase2_stopping.py$/ && /--online/'
    nvidia-smi pmon -i 0 -c 1 -s um
    """
    try:
        output = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8',
                                 'oab-remote', payload], text=True, capture_output=True, timeout=20, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return output.strip()


def center_replay_drift(folder, wave):
    records = {'same_center_pairs': 0, 'different_center_pairs': 0, 'matched_ballots': 0,
               'answer_mismatches': 0, 'correctness_mismatches': 0, 'candidates': {}}
    for path in sorted(folder.glob(f'adaptive_w{wave}_*.json')):
        other = path.with_name(path.name.replace('adaptive_', 'static_', 1))
        if not other.is_file():
            continue
        adaptive, static = read_json(path), read_json(other)
        if adaptive['terms'] != static['terms']:
            records['different_center_pairs'] += 1
            continue
        a, b = adaptive['rows'], static['rows']
        if [row['q'] for row in a] != [row['q'] for row in b]:
            raise ValueError(f'Same-center support ballots differ in question panel: {path}')
        answer_changes = sum(left['answer'] != right['answer'] for left, right in zip(a, b))
        correct_changes = sum(bool(left['correct']) != bool(right['correct']) for left, right in zip(a, b))
        records['same_center_pairs'] += 1
        records['matched_ballots'] += len(a)
        records['answer_mismatches'] += answer_changes
        records['correctness_mismatches'] += correct_changes
        records['candidates'][path.stem.rsplit('_', 1)[1]] = {
            'pairs': len(a), 'answer_mismatches': answer_changes, 'correctness_mismatches': correct_changes,
            'adaptive_sha256': digest(path), 'static_sha256': digest(other)}
    return records


def migration_trim_status(trim, arms, manifest_sha):
    status = trim['status']
    if status not in ('FIRST_PAIR_AUDITED', 'TRIMMED_AFTER_FIRST_PAIR'):
        return status
    if trim['manifest_sha256'] != manifest_sha:
        raise ValueError('BKS first-pair handoff manifest differs')
    for name, arm in trim['arms'].items():
        observed = arms.get(f'w2_{name}_k10_greedy')
        # Mirroring may copy the decision marker before either raw receipt.
        if observed is None:
            return 'TRIMMED_RECEIPTS_SYNCING'
        if (observed['receipt_sha256'] != arm['receipt_sha256'] or not arm['zero_flips_rechecked']):
            raise ValueError('BKS first-pair handoff serving audit differs')
    return status


def migration_state(folder, split_sha, base_path, redraw_path):
    manifest = optional(folder / 'contract.json')
    if not manifest:
        return {'status': 'PENDING'}
    if manifest['split_sha256'] != split_sha or manifest['base_k50_sha256'] != digest(base_path):
        raise ValueError('Migration and baseline use different locked questions or base receipts')
    base = read_serving(base_path)
    base_receipt = read_json(base_path)
    zero_hit = [r['q'] for r in base_receipt['questions'] if not r['full_answer_coverage']]
    redraw = next(row for row in read_json(redraw_path)['results'] if row['reference_sha256'] == digest(base_path))['prefix']['50']
    if redraw['base_zero_hit_questions'] != len(zero_hit):
        raise ValueError('Novel Rescue reference panel differs')
    redraw_wins = set(redraw['winner_novel_rescue_qids'])
    progress = {p.name.removesuffix('_progress.json'): read_json(p) for p in sorted(folder.glob('*_progress.json'))}
    trigger = optional(folder / 'adaptive_wave3_trigger.json')
    manifest_waves = manifest['wave_sizes']
    starter = TrialConfig(manifest['seed'], manifest_waves[0], manifest_waves[1], 1024)
    incumbent = optional(folder / 'records/shared_base_dev.json')
    checkpoints = {}
    for branch in MIGRATION_ARMS:
        first = optional(folder / f'records/{branch}_gate_w1.json')
        if first and incumbent:
            checkpoints[branch] = {'wave1': gate(incumbent, first, starter)[1]}
        for wave in range(2, len(manifest_waves) + 1):
            pool = optional(folder / f'pools/{branch}_w{wave}.json')
            if pool is None:
                continue
            checkpoints.setdefault(branch, {})[f'wave{wave}'] = {
                'gates': pool['gates'], 'candidates': len(pool['candidates']), 'offline': pool['offline'],
                'terminal_terms': pool['terminal_terms']}
    arms = {}
    for wave in range(2, len(manifest_waves) + 1):
        for branch in MIGRATION_ARMS:
            for k in MIGRATION_SIZES:
                for label in ('greedy', 'warm'):
                    path = folder / 'serving' / (f'{branch}_w{wave}_k{k}' + ('_warm' if label == 'warm' else '') + '.json')
                    measurement = optional_measurement(path, base['winner_correct'])
                    if not measurement:
                        continue
                    receipt = read_json(path)
                    if not receipt['vote_identity']['checked'] or receipt['vote_identity']['flips']:
                        raise ValueError(f'Migration arm needs a verified exact-stop audit: {path}')
                    if receipt['k'] != k or receipt['temperature'] != (.3 if label == 'warm' else 0.):
                        raise ValueError(f'Migration receipt differs from its arm: {path}')
                    measurement['novel_rescue'] = rescue_summary(receipt['questions'], zero_hit, redraw_wins)
                    arms[f'w{wave}_{branch}_k{k}_{label}'] = measurement
    comparisons, warming = {}, {}
    for arm_name, warm in arms.items():
        if not arm_name.endswith('_warm'):
            continue
        greedy = arms.get(arm_name.removesuffix('_warm') + '_greedy')
        if greedy:
            pair = [warm['winner_correct'], greedy['winner_correct']]
            warming[arm_name.removesuffix('_warm')] = {
                'test': contrast(*pair), 'novel_rescue': contrast(*[[wins[q] for q in zero_hit] for wins in pair])}
    for wave in range(2, len(manifest_waves) + 1):
        for k in MIGRATION_SIZES:
            for label in ('greedy', 'warm'):
                static = arms.get(f'w{wave}_static_k{k}_{label}')
                adaptive = arms.get(f'w{wave}_adaptive_k{k}_{label}')
                if not (static and adaptive):
                    continue
                pair = [adaptive['winner_correct'], static['winner_correct']]
                comparisons[f'w{wave}_k{k}_{label}'] = {
                    'test': contrast(*pair),
                    'novel_rescue': contrast(*[[wins[q] for q in zero_hit] for wins in pair])}
    complete = optional(folder / 'summary.json')
    trim = optional(folder / 'budget_trim.json')
    manifest_sha = digest(folder / 'contract.json')
    status = 'COMPLETE' if complete and complete.get('status') == 'COMPLETE' else 'RUNNING'
    if trim and status != 'COMPLETE':
        status = migration_trim_status(trim, arms, manifest_sha)
    return {'status': status, 'budget_trim': trim,
            'manifest_sha256': manifest_sha, 'progress': progress, 'checkpoints': checkpoints,
            'wave3_trigger': None if trigger is None else trigger['run'],
            'same_center_replay_drift': {str(wave): center_replay_drift(folder / 'records', wave)
                                         for wave in range(2, len(manifest_waves) + 1)},
            'novel_zero_hit_qids': zero_hit, 'redraw_k50_winner_qids': sorted(redraw_wins),
            'redraw_k50_any_correct_qids': redraw['any_ballot_novel_rescue_qids'],
            'arms': arms, 'adaptive_minus_static': comparisons, 'warm_minus_greedy': warming}


def factorial_shape(result):
    baseline = result.get('base_1x20')
    if baseline is None:
        return {}
    output = {}
    for family in ('top', 'tandem', 'random'):
        order = [(m, result.get(f'{family}_{m}x{20 // m}')) for m in (2, 4, 5, 10, 20)]
        available = [(m, row) for m, row in order if row is not None]
        if not available:
            continue
        peak_m, peak = max(available, key=lambda pair: pair[1]['accuracy_pct'])
        endpoint, greedy = result.get(f'{family}_20x1'), result.get(f'{family}_20x1_greedy')
        output[family] = {
            'warm_grid': {'1': baseline['accuracy_pct'], **{str(m): row['accuracy_pct'] for m, row in available}},
            'observed_peak_cell': peak['name'], 'grid_complete': len(available) == 5,
            'peak_vs_base1x20': contrast(peak['winner_correct'], baseline['winner_correct']),
            'peak_vs_warm_20x1': contrast(peak['winner_correct'], endpoint['winner_correct']) if endpoint else None,
            'peak_vs_greedy_20x1': contrast(peak['winner_correct'], greedy['winner_correct']) if greedy else None,
        }
    return output


def recompute_weighted(task, folder, baseline, weight_rows, base20=None):
    if not weight_rows:
        return {}
    specs = {}
    sent = {}
    if task == 'factorial':
        for policy in read_json(folder / 'contract.json')['rules']:
            specs[policy['name']] = policy
        for name, roster in weight_rows.items():
            for method in ('uniform', 'softmax', 'eb'):
                result = roster['methods'][method]
                sent[f'{name}/{method}'] = specs[name] | {'name': f'{name}/{method}',
                    'weights': result['weights_in_original_ballot_order']}
        winners = {name: cell['winner_correct'] for name, cell in read_grid(folder, sent.values()).items()}
    else:
        winners = {}
        for name, roster in weight_rows.items():
            receipt = read_json(folder / 'test' / f'{name}.json')
            ballots = ballot_matrix(receipt, 256)
            groups = canonical_groups([[row['answer'] for row in rows] for rows in ballots])
            correct = np.asarray([[row['correct'] for row in rows] for rows in ballots], dtype=bool)
            rank = np.argsort(receipt['fixed_tie_priority'])
            for method in ('uniform', 'softmax', 'eb'):
                weights = np.asarray(roster['methods'][method]['weights_in_original_ballot_order'], dtype=int)
                result = vote(groups, correct, weights, tie_priority=rank)
                winners[f'{name}/{method}'] = result['wins'].tolist()
    output = {}
    for key, flags in winners.items():
        name, method = key.rsplit('/', 1)
        metrics = weight_rows[name]['methods'][method]
        if metrics['exact_flips'] != 0 or sum(flags) * 100 / len(flags) != metrics['accuracy_pct']:
            raise ValueError(f'Weighted receipts differ for {task} {key}')
        output[key] = {**metrics, 'eta': weight_rows[name]['estimate']['eta'], 'correct': sum(flags),
                       'versus_base_k50': contrast(flags, baseline),
                       'versus_base_1x20': contrast(flags, base20) if base20 is not None else None}
    return output


def zero_shot_queue_state(path):
    if not path.is_file():
        return {'launch': None, 'failure': None}
    lines = path.read_text(errors='replace').splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith('STARTING ')]
    i = starts[-1] if starts else len(lines)
    final_attempt = '\n'.join(lines[i:])
    failure = None
    if 'OutOfMemoryError' in final_attempt or 'CUDA out of memory' in final_attempt:
        failure = 'CUDA OOM'
    elif 'No available memory for the cache blocks' in final_attempt:
        failure = 'vLLM KV-cache allocation failed'
    return {'launch': lines[i] if starts else None, 'failure': failure}


def zero_shot_state(folder, task, split_hashes, base_sha=None):
    marker = folder / 'contract.json'
    manifest = optional(marker)
    status = optional(folder / 'status.json')
    launch = zero_shot_queue_state(folder / 'queue.log')
    dispatch = optional(folder / 'dispatch_status.json')
    dispatch_state = dispatch.get('state') if dispatch else None
    runtime_status = {'run_status': status, 'dispatch_status': dispatch, 'queue': launch}
    if not manifest:
        return {'status': dispatch_state or 'WAITING_FOR_GPU', 'cells': {}} | runtime_status
    if (manifest['task'] != task or manifest['test_count'] != 256 or manifest['split_sha256'] not in split_hashes
            or manifest['support_count'] or manifest['dev_count'] or manifest['discovery_gpu_s']
            or manifest['archived_k50_sha256'] != base_sha):
        raise ValueError(f'Zero-shot run differs from the frozen test-only contract: {folder}')
    summary = optional(folder / 'summary.json')
    fallback = 'RUNNING' if launch['failure'] is None else 'ATTEMPT_FAILED'
    output = {'status': dispatch_state or fallback, 'cells': {}, 'contract_sha256': digest(marker),
              'primary_recipe': manifest.get('primary_recipe'), 'perturbation': manifest.get('weight_law')} | runtime_status
    if summary is not None:
        if summary['contract_sha256'] != output['contract_sha256']:
            raise ValueError(f'Zero-shot summary references another contract: {folder}')
        for row in summary['results']:
            if len(row.get('winner_correct', [])) != 256 or row.get('exact_flips') != 0:
                raise ValueError(f'Zero-shot result lacks a complete exact test ballot replay: {folder}')
            output['cells'][row['name']] = row
        if summary['status'] == 'COMPLETE' or (dispatch_state is None and launch['failure'] is None):
            output['status'] = summary['status']
    return output


def cross_regime_countdown(zero, factorial, migration):
    cells = zero['cells']
    if not cells:
        return {}
    primary = zero['primary_recipe'] or {}
    primary_name = (f's{primary["sigma"]:g}_{primary["experts"]}x{primary["repeats"]}'
                    f'_t{primary["temperature"]:g}') if primary else None
    output = {}
    for name, zero_row in cells.items():
        if not zero_row['sigma']:
            continue
        config = (zero_row['experts'], zero_row['repeats'], zero_row['temperature'])
        d120 = {label: contrast(row['winner_correct'], zero_row['winner_correct'])
                for label, row in factorial.items()
                if (row['experts'], row['repeats'], row['temperature']) == config}
        multibranch = {label: contrast(row['winner_correct'], zero_row['winner_correct'])
                       for label, row in migration.get('arms', {}).items()
                       if (row['k'], 1, row['temperature']) == config}
        output[name] = {'predeclared_primary': name == primary_name, 'dense_d120_minus_d0': d120,
                        'bks_low_rank_minus_dense_d0_cross_backend': multibranch}
    return output


def contrastive_state(folder, *, locked_split=None, reference=None):
    launch = optional(folder/'dispatch_status.json')
    progress = optional(folder/'progress.json')
    spectral = optional(folder/'spectral_summary.json')
    steering = optional(folder/'steering_summary.json')
    comparisons = {}
    if spectral and reference and (reference/'split.json').is_file():
        contract = read_json(folder/'contract.json')
        data = read_json(locked_split)
        if (contract['split_sha256'] != digest(locked_split)
                or read_json(reference/'split.json')['test'] != data['test']):
            raise ValueError('Representation and formal GSM8K question panels differ')
        for name in ('base_k50_batched', 'top10_uniform_exact', 'tandem10_uniform_exact'):
            path = reference/'serving'/f'{name}.json'
            receipt = optional(path)
            if receipt is None:
                continue
            rows = receipt['questions']
            if [row['q'] for row in rows] != list(range(len(data['test']))):
                raise ValueError(f'Invalid ordered GSM8K references at {path}')
            baseline = [row['correct'] for row in rows]
            comparisons[name] = {'receipt_sha256': digest(path), 'contrasts': {
                f'k{k}/{method}': contrast(cell['wins'], baseline)
                for k, policy in spectral['test_arms'].items() for method, cell in policy.items()}}
    return {'dispatch': launch, 'progress': progress, 'spectral': spectral, 'steering': steering,
            'aligned_archived_vllm_comparisons': comparisons}


def collect(root, remote=False):
    method = root / 'method_sprint'
    a6000 = method / 'a6000'
    factorial, dual = a6000 / 'factorial_seed2861_independent', a6000 / 'dual_axis'
    verdict = locked_verdict(root)
    base_path = root / 'formal_seed2861/serving/base_k50_batched.json'
    formal_root = root / 'bks_lora_campaign'
    formal_path = formal_root / 'qwen_countdown_seed2861'
    progress = optional(formal_path / 'progress.json')
    formal_summary = optional(formal_path / 'serving/summary.json')
    base_sha = digest(base_path)
    source = Path(__file__).resolve().parent
    formal_input = source / 'formal_split_seed2861.json'
    if read_json(formal_input)['test'] != read_json(base_path.parent.parent / 'split.json')['test']:
        raise ValueError('D0 Countdown manifest and locked formal archive are not question-aligned')
    zero = {
        'countdown': zero_shot_state(a6000 / 'zero_shot_countdown', 'countdown',
                                     {digest(formal_input), verdict['split_sha256']}, base_sha),
        'gsm8k': zero_shot_state(a6000 / 'zero_shot_gsm8k', 'gsm8k',
                                 {digest(source / 'phase23_gsm8k_split_seed2861.json')}),
    }
    migration = migration_state(method / 'bks/lowrank_multibranch_v1', verdict['split_sha256'],
                                base_path, method / 'base_redraw_novel_rescue.json')
    reference = verdict['dual_axis'].get('base_k50_batched', verdict['archive'])['winner_correct']
    base20 = verdict['factorial'].get('base_1x20', {}).get('winner_correct')
    weights = {key: recompute_weighted(key, folder, reference, verdict['weight_replays'][key], base20)
               for key, folder in (('factorial', factorial), ('dual_axis', dual))}
    return {'updated_at': datetime.now().astimezone().isoformat(), 'locked_n': verdict['n'],
            'base_k50': verdict['archive'], 'locked_split_sha256': verdict['split_sha256'],
            'factorial': {'cells': verdict['factorial'], 'ticket_receipts': len(list((factorial / 'test').glob('*.json'))),
                          'expected_tickets': 155, 'expected_cells': 19, 'worker_status': [
                              optional(factorial / f'worker{i}_status.json') for i in range(2)],
                          'dev_selected_interior': verdict['factorial_dev_selected_interior'],
                          'exploratory_curves': factorial_shape(verdict['factorial']),
                          'replication_checks': verdict['replication_checks']},
            'dual_axis': {'arms': verdict['dual_axis'], 'expected_arms': 4, 'status': optional(dual / 'status.json')},
            'weight_replays': weights,
            'bks_migration': migration, 'zero_shot': zero,
            'contrastive': {'countdown': contrastive_state(method/'bks/contrastive_countdown'),
                'gsm8k': contrastive_state(method/'bks/contrastive_gsm8k',
                    locked_split=source/'phase23_gsm8k_split_seed2861.json',
                    reference=root/'phase23/qwen7b_gsm8k_seed2861')},
            'cross_regime_countdown': cross_regime_countdown(zero['countdown'], verdict['factorial'], migration),
            'bks_formal_and_phase23': {
                'bks_formal_queue': optional(formal_root / 'status.json'), 'bks_formal_progress': progress,
                'bks_formal_serving_summary': formal_summary,
                'a6000_phase23': phase_state(root / 'phase23'),
                'phase23_live_gpu_probe': phase_probe() if remote else None}}


def fmt_delta(result):
    if result is None:
        return '—'
    lo, hi = result['paired_bootstrap_95_pp']
    return f'{result["accuracy_delta_pp"]:+.2f} [{lo:+.2f}, {hi:+.2f}]'


def formal_bks_progress(progress):
    if not progress:
        return 'PENDING'
    if 'done' in progress and 'total' in progress:
        return f'{progress["phase"]} {progress["done"]}/{progress["total"]}'
    return progress['phase']


def markdown(data):
    fact, dual = data['factorial'], data['dual_axis']
    migration, ops = data['bks_migration'], data['bks_formal_and_phase23']
    a6000 = ops['a6000_phase23']
    contrastive = data.get('contrastive', {})
    migration_progress = '、'.join(f'{name} {p["records"]}/{p["total"]}' for name, p in migration.get('progress', {}).items())
    bks_progress = formal_bks_progress(ops['bks_formal_progress'])
    if ops['bks_formal_queue']:
        bks_progress += f'，`{ops["bks_formal_queue"].get("current", "PENDING")}`' 
    if ops['bks_formal_serving_summary']:
        bks_progress += '，服务已出汇总'
    lines = ['# 联合缩放锁定实验战报', '', f'更新时间 {data["updated_at"]}。Countdown 锁定测试为 {data["locked_n"]} 题。', '',
             '| 实验 | 已完整写回的进度 |', '|---|---|',
             f'| A6000 Factorial | {len(fact["cells"])}/{fact["expected_cells"]} 格，{fact["ticket_receipts"]}/{fact["expected_tickets"]} 个锁定票箱 |',
             f'| A6000 Dual Axis | {len(dual["arms"])}/{dual["expected_arms"]} 臂，当前 `{(dual["status"] or {}).get("arm", (dual["status"] or {}).get("state", "PENDING"))}` |',
             f'| BKS 低秩迁移 | {migration_progress or "PENDING"}，Wave 3 门控 `{migration.get("wave3_trigger")}`，'
             f'`{migration["status"]}` |',
             f'| BKS 正式 LoRA / A6000 Phase23 | {bks_progress} / `{a6000["current"] or a6000["stage"] or "PENDING"}`，K50 在线策略 {len(a6000["online_k50_completed"])}/2 |',
             *(f'| BKS 表示适配 {task} | `{(row["dispatch"] or {}).get("state", "PENDING")}`，'
               f'{(row["progress"] or {}).get("phase", "待前向")} |' for task, row in contrastive.items()),
             '', '## Countdown 锁定对决', '',
             '| 实验 | 配置 | 温度 | 答对 / 256 | 精度 % | 覆盖 % | 聚合损失 pp | 错误相关 | Δ vs Base K50 pp [95% CI] |',
             '|---|---|---:|---:|---:|---:|---:|---:|---|']
    for label, cells in (('归档', {'Base K50': data['base_k50']}), ('Dual Axis', dual['arms']), ('Factorial', fact['cells'])):
        for name, row in sorted(cells.items(), key=lambda pair: (-pair[1]['accuracy_pct'], pair[0])):
            comparison = row.get('versus_live_base_k50', row.get('versus_archived_base_k50'))
            lines.append(f'| {label} | {name} | {row["temperature"]:.2f} | {sum(row["winner_correct"])} |'
                         f' {row["accuracy_pct"]:.2f} | {row["coverage_pct"]:.2f} | {row["aggregation_loss_pp"]:.2f} |'
                         f' {row["error"]["mean_error_pearson"]:.3f} | {fmt_delta(comparison)} |')
    lines += ['', '### 固定 20 票、同温度曲线', '',
              '| 名单 | 1×20 | 2×10 | 4×5 | 5×4 | 10×2 | 20×1 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for name, curve in fact['exploratory_curves'].items():
        values = curve['warm_grid']
        scores = ' | '.join(f'{values[m]:.2f}%' if m in values else 'PENDING' for m in ('1', '2', '4', '5', '10', '20'))
        lines.append(f'| {name} | {scores} |')
    lines += ['', '与 Base 1×20、同温纯权重端、贪心端的配对比较见 JSON。'
             '按锁定集挑出的峰值及其普通配对区间仅用于描述。', '',
             '### 同票箱权重回放', '',
             '| 实验 / 配置 | 权重 | 答对 / 256 | 精度 % | Δ vs Base 1×20 pp [95% CI] | Δ vs Base K50 pp [95% CI] |',
             '|---|---|---:|---:|---|---|']
    for label, cells in data['weight_replays'].items():
        for name, row in cells.items():
            config, method = name.rsplit('/', 1)
            if label == 'factorial' and config not in ('top_5x4', 'tandem_20x1', 'tandem_20x1_greedy',
                                                        fact['dev_selected_interior']):
                continue
            lines.append(f'| {label} / {config} | {method} | {row["correct"]} | {row["accuracy_pct"]:.2f} |'
                         f' {fmt_delta(row["versus_base_1x20"])} | {fmt_delta(row["versus_base_k50"])} |')
    lines += ['', '## BKS 迁移门控与 Novel Rescue', '']
    trigger = migration.get('wave3_trigger')
    trim = migration.get('budget_trim')
    if trim and migration['status'] == 'WAITING_FOR_FIRST_PAIR':
        lines.append('GPU 交接等待首组双臂、256 题、K10 贪心完整回执。')
    if trim and migration['status'] == 'TRIMMED_AFTER_FIRST_PAIR':
        lines.append(f'首组双臂 K10 已重算零翻转并释放迁移会话。两臂共享 '
                     f'{len(trim["shared_voter_ids"])}/10 个候选，精度差 '
                     f'{fmt_delta(trim["adaptive_minus_static"])} pp。')
    if trigger is None:
        lines.append('Wave 3 触发结果尚未写回。')
    for branch, checkpoints in migration.get('checkpoints', {}).items():
        first = checkpoints.get('wave1')
        if first:
            lines.append(f'- {branch} Wave 1 门控 {"通过" if first["accepted"] else "未通过"}，dev 差值 {first["delta_pp"]:+.2f} pp。')
        for wave in ('wave2', 'wave3'):
            saved = checkpoints.get(wave)
            if saved:
                decision = saved['gates'][-1]
                lines.append(f'- {branch} {wave} 门控 {"通过" if decision["accepted"] else "未通过"}，'
                             f'dev 差值 {decision["delta_pp"]:+.2f} pp，累计离线 {saved["offline"]["pairs"]:,} 对。')
    for wave, paired in migration.get('same_center_replay_drift', {}).items():
        n = paired['matched_ballots']
        if n:
            lines += ['', f'Wave {wave} 已写回 {paired["same_center_pairs"]} 个完全同权重方向的两卡重跑。'
                      f'其中规范化答案不同 {paired["answer_mismatches"]}/{n} 张，正误不同 '
                      f'{paired["correctness_mismatches"]}/{n} 张。两臂若立足同一中心，最终差值不能归因于中心迁移。']
    if migration.get('novel_zero_hit_qids'):
        lines += ['', f'历史 Base K50 零命中题共 {len(migration["novel_zero_hit_qids"])} 道。'
                  f'独立 Base K50 在其中以投票答对 {len(migration["redraw_k50_winner_qids"])} 道，'
                  f'任一票命中 {len(migration["redraw_k50_any_correct_qids"])} 道。']
    if migration.get('arms'):
        lines += ['', '| 配置 | 精度 % | 投票攻克 | 任一票命中 | Δ vs Base 重抽 pp [95% CI] |',
                  '|---|---:|---:|---:|---|']
        for name, arm in sorted(migration['arms'].items()):
            rescue = arm['novel_rescue']
            lines.append(f'| {name} | {arm["accuracy_pct"]:.2f} | {len(rescue["winner_qids"])} |'
                         f' {len(rescue["any_correct_qids"])} | {fmt_delta(rescue["against_redraw_k50"])} |')
    else:
        lines += ['', '迁移锁定服务臂尚未产生完整回执。']
    lines += ['', '## D=0 测试时随机扰动与联合采样', '',
              '| 题集 | 配置 | 温度 | 精度 % | 覆盖 % | 聚合损失 pp | Δ vs 同温 Base 1×20 pp [95% CI] |',
              '|---|---|---:|---:|---:|---:|---|']
    for task, state in data['zero_shot'].items():
        if not state['cells']:
            dispatch = state['dispatch_status'] or {}
            fail = state['queue'].get('failure') if not dispatch else None
            detail = f'，GPU{dispatch["gpu"]} / 尝试 {dispatch["attempt"]}' if dispatch else ''
            lines.append(f'| {task} | `{state["status"]}`' + detail + (f'，{fail}' if fail else '') + ' | | | | | |')
        for name, row in sorted(state['cells'].items(), key=lambda item: (-item[1]['accuracy_pct'], item[0])):
            lines.append(f'| {task} | {name} | {row["temperature"]:.2f} | {row["accuracy_pct"]:.2f} |'
                         f' {row["coverage_pct"]:.2f} | {row["aggregation_loss_pp"]:.2f} |'
                         f' {fmt_delta(row.get("versus_matched_base_1x20"))} |')
    lines += ['', '跨层配对限于同一 Countdown 锁定集、同 M×R 及同温度。D=0 采用未筛选的稠密 Gaussian，'
              'D=120 采用经支持集筛选的稠密专家。BKS 采用非合并低秩，跨后端差值仅作描述。GSM8K 单列。']
    for name, aligned in data['cross_regime_countdown'].items():
        if not aligned['predeclared_primary']:
            continue
        lines += ['', f'D=0 主配置 `{name}` 的同配额 D=120 对照。']
        for label, difference in aligned['dense_d120_minus_d0'].items():
            lines.append(f'- `{label}` 减 D=0 为 {fmt_delta(difference)} pp。')
    if ops['phase23_live_gpu_probe']:
        lines += ['', '## Phase23 直连快照', '', '```text', ops['phase23_live_gpu_probe'], '```']
    return '\n'.join([*lines, ''])


def atomic_report(path, content):
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, encoding='utf-8', delete=False) as fp:
        fp.write(content)
    Path(fp.name).replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default=ROOT, type=Path)
    parser.add_argument('--watch', type=float, default=0)
    parser.add_argument('--probe-phase23', action='store_true')
    args = parser.parse_args()
    out = args.root / 'method_sprint/joint_campaign_scoreboard.json'
    with out.with_suffix('.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                result = collect(args.root, args.probe_phase23)
                atomic_json(out, result)
                atomic_report(out.with_suffix('.md'), markdown(result))
            except (OSError, ValueError, KeyError) as exc:
                if not args.watch:
                    raise
                print(f'{datetime.now().astimezone().isoformat()} Receipt validation: {exc}', flush=True)
            if not args.watch:
                break
            time.sleep(args.watch)


if __name__ == '__main__':
    main()
