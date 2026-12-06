#!/usr/bin/env python3
"""Single-stream Qwen Base MATH L3–5 dev pilot with two ballot replays."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import fcntl
from pathlib import Path
import sys
import time

import numpy as np

from contrastive_runtime import BOX_SITES, TOP_P, ContrastiveRuntime
from contrastive_campaign import frozen_assignments, save_npz
from formal_discovery import atomic_json, digest, read_json

PANEL_SIZE, DRAW_COUNT = 64, 20
CAPS = (1024, 2048)
LAYERS = (14, 27)
FEATURES = tuple(f'l{layer}_{site}' for layer in LAYERS for site in BOX_SITES)
TEMPERATURE, STREAM, SEED = .6, 491, 20261204
RESOLVED = {'value', 'symbolic', 'structured'}


def normalized_plurality(answers, equivalent=str.__eq__):
    """Return all slots in the plurality group. Ties prefer the first slot."""
    groups = []
    for slot, value in enumerate(answers):
        if value:
            group = next((group for group in groups if equivalent(value, answers[group[0]])), None)
            if group is None:
                groups.append([slot])
            else:
                group.append(slot)
    return max(groups, key=len, default=[])


def summarize_rows(rows, *, n, k, cap, equivalent=None):
    by_question = [[] for _ in range(n)]
    for row in rows:
        if row['member'] < k:
            by_question[row['q']].append(row['outcomes'][str(cap)])
    if any(len(group) != k for group in by_question):
        raise ValueError(f'Expected exactly {k} draws for every question')
    cutoff = sum(cell['finish_reason'] == 'length' for group in by_question for cell in group)
    result = {'questions': n, 'ballots': n*k, 'cap': cap, 'truncation_count': cutoff,
              'truncation_pct': 100*cutoff/(n*k),
              'generated_tokens': sum(cell.get('tokens', 0) for group in by_question for cell in group)}
    for label, answer, flag in (('official', 'strict_answer', 'strict_correct'),
                                ('normalized', 'normalized_key', 'normalized_correct')):
        outcomes = []
        for q, group in enumerate(by_question):
            answers = [cell.get(answer, cell.get('normalized_answer', '')) for cell in group]
            flags = [bool(cell[flag]) for cell in group]
            compare = equivalent if label == 'normalized' and equivalent else str.__eq__
            winner_slots = normalized_plurality(answers, compare)
            groups = defaultdict(set)
            for token, yes in zip(answers, flags):
                if token:
                    groups[token].add(yes)
            resolved = [cell.get('normalized_kind') in RESOLVED and cell.get('gold_kind') in RESOLVED
                        for cell in group]
            outcomes.append({'q': q, 'correct': bool(winner_slots and flags[winner_slots[0]]), 'coverage': any(flags),
                             'winner': answers[winner_slots[0]] if winner_slots else '',
                             'winner_votes': len(winner_slots), 'correct_votes': sum(flags),
                             'abstentions': sum(not token for token in answers),
                             'mixed_parsed': any(flags) and any(a and not y for a, y in zip(answers, flags)),
                             'mixed_resolved': (any(r and y for r, y in zip(resolved, flags))
                                                and any(r and not y for r, y in zip(resolved, flags))),
                             'group_label_conflicts': sum(len(values) > 1 for values in groups.values())})
        correct = np.array([item['correct'] for item in outcomes])
        covered = np.array([item['coverage'] for item in outcomes])
        loss = covered & ~correct
        resample = np.random.default_rng(9326).integers(0, n, size=(5000, n))
        bootstrap = {name: (np.quantile(metric[resample].mean(axis=1), [.025, .975])*100).tolist()
                     for name, metric in (('accuracy_pct', correct), ('coverage_pct', covered),
                                          ('aggregation_loss_pp', loss))}
        abstentions = sum(item['abstentions'] for item in outcomes)
        cross_labels = sum(bool(item['group_label_conflicts']) for item in outcomes)
        if label == 'normalized' and cross_labels:
            raise ValueError('Equivalent answer ballots disagree on correctness')
        result[label] = {'accuracy_pct': float(100*correct.mean()), 'coverage_pct': float(100*covered.mean()),
                         'aggregation_loss_pp': float(100*loss.mean()), 'coverage_miss_count': int((~covered).sum()),
                         'covered_but_wrong_count': int(loss.sum()), 'stats_question_bootstrap_95': bootstrap,
                         'abstention_count': abstentions, 'abstention_pct': 100*abstentions/(n*k),
                         'mixed_parsed_question_count': sum(item['mixed_parsed'] for item in outcomes),
                         'mixed_resolved_question_count': sum(item['mixed_resolved'] for item in outcomes),
                         'response_parser_kind_counts': dict(Counter(
                             cell['normalized_kind'] for group in by_question for cell in group
                             if 'normalized_kind' in cell)) if label == 'normalized' else {},
                         'questions_with_group_label_conflict': cross_labels, 'by_question': outcomes}
    return result


def panel_settings(panel):
    if panel == 'support-extra':
        return 80, 8, 594
    return (120, 8, 593) if panel == 'support' else (PANEL_SIZE, DRAW_COUNT, STREAM)


def validate_manifest(data, panel='dev'):
    if panel.startswith('support') and set(data) - {'support', 'provenance'}:
        raise ValueError('Expected a support-only manifest')
    questions = data['support' if panel.startswith('support') else panel]
    size, _, _ = panel_settings(panel)
    ids = [item['source_row_id'] for item in questions]
    if (len(questions) != size or len(set(ids)) != size
            or not all(item['level'] in ((5,) if panel == 'support-extra' else (3, 4, 5)) for item in questions)
            or any(not item['ground_truth'] or not item['messages'] for item in questions)):
        raise ValueError(f'Expected {size} unique frozen labeled MATH L3–5 {panel} questions')
    return questions


def freeze(path, contract):
    if path.is_file() and read_json(path) != contract:
        raise ValueError(f'Run contract changed: {path}')
    atomic_json(path, contract)


def score_ballot(row, item, grade):
    outcomes = {}
    for cap, window in ((2048, row), (1024, row['prefix'])):
        score = grade(window['text'], item) if (cap == 2048 or window['text'] != row['text']) else outcomes['2048']
        outcomes[str(cap)] = {key: score[key] for key in (
            'strict_answer', 'strict_correct', 'normalized_answer', 'normalized_key', 'normalized_correct',
            'normalized_kind', 'gold_kind')}
        for key in ('tokens', 'finish_reason', 'mean_logprob', 'self_certainty', 'pre_boxed_mean_logprob',
                    'pre_boxed_self_certainty', 'boxed_marker_count', 'pre_boxed_step', 'last_boxed_step'):
            outcomes[str(cap)][key] = window[key]
        outcomes[str(cap)]['neg_length'] = -window['tokens']
        outcomes[str(cap)]['pre_boxed_neg_length'] = (
            -window['pre_boxed_step'] if window['pre_boxed_step'] is not None else None)
    return {key: row[key] for key in ('q','member','token_ids','text','prompt_tokens')} | {'outcomes': outcomes}


def manifest_contract(args):
    from math_pilot_data import LEGACY, REMOTE_LEGACY

    panel = getattr(args, 'panel', 'dev')
    questions, draws, stream = panel_settings(panel)
    model_config = args.model/'config.json'
    here = Path(__file__).resolve().parent
    paths = {name: here/name for name in ('math_pilot.py', 'math_pilot_data.py', 'contrastive_runtime.py',
                                         'contrastive_campaign.py', 'formal_discovery.py')}
    paths['legacy_math_judge'] = LEGACY if LEGACY.is_file() else REMOTE_LEGACY
    return {'protocol': f'qwen_base_math_l345_{panel}{questions}x{draws}_v1',
            'panel': panel, 'split_sha256': digest(args.manifest),
            'model_config_sha256': digest(model_config), 'code_sha256': {name:digest(path) for name,path in paths.items()},
            'context_max_position_embeddings': read_json(model_config)['max_position_embeddings'],
            'seed': SEED, 'stream': stream, 'temperature': TEMPERATURE, 'top_p': TOP_P,
            'max_new_tokens': CAPS[1], 'replay_prefix_tokens': CAPS[0], 'batch_size': args.batch,
            'draws': draws, 'questions': questions, 'sites': list(FEATURES),
            'feature_markers': 'First boxed/fbox opening marker defines the primary feature; missing is NaN; last onset also logged.',
            'cost_policy': '1024 replays prefixes of the actual 2048 stream. Timing measures actual forwards and capture.'}


def render_summary(summary):
    learning = summary['gate']['state'] == 'SUPPORT_CAPTURE_COMPLETE'
    learning_count = summary['arms']['2048']['8']['questions']
    scope = f'{learning_count} 道 support × 8 票' if learning else '64 道 dev × 20 票'
    lines = ['# MATH L3–5 Base 票箱', '', f'{scope}。1024 为同一 2048 生成的前缀回放。', '',
             '| 口径 | 单票上限 | 预算 | 精度 % | 覆盖 % | 聚合损失 pp | 真实混合题 | 截断 % | 弃权 % |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for cap, cells in summary['arms'].items():
        for k, result in cells.items():
            for label in ('official','normalized'):
                row = result[label]
                lines.append(f'| {label} | {cap} | {k} | {row["accuracy_pct"]:.2f} | {row["coverage_pct"]:.2f} | '
                             f'{row["aggregation_loss_pp"]:.2f} | {row["mixed_parsed_question_count"]} | '
                             f'{result["truncation_pct"]:.2f} | {row["abstention_pct"]:.2f} |')
    loss = summary['gate']['numeric_loss_pp']
    mixed = summary['gate']['mixed_resolved_question_count']
    lines += ['', f'规范化余量为 {loss:.2f} pp，解析后同题正反票俱全 {mixed} 道。'
              f'票箱用途为 {summary["gate"]["state"]}。', '']
    return '\n'.join(lines)


def run(args):
    sys.path.insert(0, str(args.checkout))
    from math_pilot_data import grade

    panel = getattr(args, 'panel', 'dev')
    _, draws, stream = panel_settings(panel)
    questions = validate_manifest(read_json(args.manifest), panel)
    locked = args.out/'contract.json'
    freeze(locked, manifest_contract(args))
    options = {'model': str(args.model), 'official_checkout': str(args.checkout), 'seed': SEED,
               'task': 'math_pilot', 'max_tokens': CAPS[1]}
    work = frozen_assignments(len(questions), range(draws))
    generation_panel = 'support' if panel.startswith('support') else panel
    runtime = None
    rows, hashes, gpu_s, judge_s = [], {}, 0., 0.
    for start in range(0, len(work), args.batch):
        block = work[start:start+args.batch]
        name = f'{start:06d}'
        path, features = args.out/'ballots'/f'{name}.json', args.out/'features'/f'{name}.npz'
        if not path.is_file():
            if runtime is None:
                runtime = ContrastiveRuntime(options, {'support': [], 'dev': [], 'test': []} | {generation_panel: questions},
                                             layers=LAYERS, messages=lambda item: item['messages'],
                                             score=lambda _text, _question: ('',False,0.))
                atomic_json(args.out/f'setup_{time.time_ns()}.json', {'setup_s': runtime.setup_s,
                            'torch': runtime.torch.__version__, 'device': runtime.torch.cuda.get_device_name()})
            tick = time.perf_counter()
            generated, arrays = runtime.generate(generation_panel, block, temperature=TEMPERATURE, stream=stream,
                                                 feature_keys=FEATURES, prefix_cap=CAPS[0])
            elapsed = time.perf_counter()-tick
            expected = {*FEATURES, *(f'{name}_at{CAPS[0]}' for name in FEATURES)}
            if (set(arrays) != expected or any(len(matrix) != len(block) for matrix in arrays.values())
                    or [(row['member'],row['q']) for row in generated] != block):
                raise ValueError('Generation output differs from the frozen schedule')
            tick = time.perf_counter()
            scored = [score_ballot(row, questions[row['q']], grade) for row in generated]
            grading = time.perf_counter() - tick
            save_npz(features, arrays)
            atomic_json(path, {'rows':scored, 'features_sha256': digest(features), 'generation_wall_s':elapsed,
                               'grading_wall_s':grading})
        data = read_json(path)
        if ([(r['member'],r['q']) for r in data['rows']] != block or digest(features) != data['features_sha256']):
            raise ValueError(f'Invalid paired resume at {path}')
        rows.extend(data['rows'])
        hashes[name] = {'ballots_sha256': digest(path), 'features_sha256': data['features_sha256']}
        gpu_s += data['generation_wall_s']
        judge_s += data['grading_wall_s']
        atomic_json(args.out/'progress.json', {'status':'RUNNING','completed_ballots':len(rows),'total_ballots':len(work),
                                              'generation_wall_s':gpu_s,'grading_wall_s':judge_s})
        print(f'MATH {panel} {len(rows)}/{len(work)}', flush=True)
    budgets = (8,) if panel.startswith('support') else (8, 20)
    arms = {str(cap): {str(k): summarize_rows(rows, n=len(questions), k=k, cap=cap)
                       for k in budgets} for cap in CAPS}
    diagnostic = arms['2048'][str(draws)]['normalized']
    gate_state = ('SUPPORT_CAPTURE_COMPLETE' if panel == 'support' else
                  'DISCUSS_MATH_NEXT' if diagnostic['aggregation_loss_pp'] >= 10
                  and diagnostic['mixed_resolved_question_count'] >= 12 else 'DISCUSS_GPQA_OR_GENERATION_TARGET')
    loss, mixed = diagnostic['aggregation_loss_pp'], diagnostic['mixed_resolved_question_count']
    markers = {str(cap): {key: sum(predicate(row['outcomes'][str(cap)]) for row in rows)
                         for key, predicate in (
                            ('any_opening', lambda window: window['boxed_marker_count']>0),
                            ('multiple_openings', lambda window: window['boxed_marker_count']>1),
                            ('nonempty_pre_boxed_reasoning', lambda window: (window['pre_boxed_step'] or 0)>0))}
               for cap in CAPS}
    summary = {'status':'COMPLETE', 'contract_sha256':digest(locked), 'arms':arms, 'features_marker_counts':markers,
               'clock_utc':datetime.now(timezone.utc).isoformat(), 'generation_wall_s':gpu_s, 'grading_wall_s':judge_s,
               'covered_file_hashes':hashes, 'gate':{'numeric_loss_pp':loss, 'mixed_resolved_question_count':mixed,
                 'predeclared_thresholds':{'numeric_loss_pp':10, 'mixed_resolved_questions':12},
                 'state':'DISCUSS_MATH_NEXT' if loss>=10 and mixed>=12 else 'DISCUSS_GPQA_OR_GENERATION_TARGET'}}
    atomic_json(args.out/'summary.json', summary)
    (args.out/'summary.md').write_text(render_summary(summary))
    atomic_json(args.out/'progress.json', {'status':'COMPLETE','completed_ballots':len(rows),'total_ballots':len(work),
                                          'generation_wall_s':gpu_s,'grading_wall_s':judge_s})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','model','checkout','out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--panel', choices=('dev', 'support', 'support-extra'), default='dev')
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    if args.batch < 1:
        parser.error('Positive batch size required')
    if args.preflight:
        validate_manifest(read_json(args.manifest), args.panel)
        manifest_contract(args)
        print('MATH_PILOT_PREFLIGHT_OK', flush=True)
        return
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__=='__main__':
    main()
