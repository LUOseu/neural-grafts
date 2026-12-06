#!/usr/bin/env python3
"""Support-frozen selector diagnostics and causal whole-ticket pruning of K12 telemetry."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from math import ceil, comb
from pathlib import Path

import numpy as np

from formal_discovery import atomic_json, digest, read_json
from math_pilot_audit import auc, bootstrap


HERE = Path(__file__).resolve().parent
BASE = 'pre_boxed_mean'
WINDOWS = (32, 64, 128)
ETAS = (5, 10, 20)
TAILS = (5, 10)
DISCARD_COUNTS = (1, 2, 3)
FILTER_CONTROLS = (BASE, 'pre_boxed_mean_raw_logprob', 'negative_length')
K = 12
FORMAL_SPLIT_SHA = '9e822b01582eccbf8f7e977765148b68fd29973b3ca422f1547d6d6730040303'
PANELS = {'support': (120, '733ca0c554e9e446dd0eb5c9c0e4163e1d717df941309eaacbe4f4637b4319d5'),
          'dev': (64, 'bda5613b0630e6fd7f628c74ce886e8d85c21700d58daf2fcee31daf830d806e')}
CANDIDATES = (BASE, *(f'entropy_top_{n:02}' for n in ETAS),
              *(f'pre_boxed_rolling_min_{w}' for w in WINDOWS),
              *(f'pre_boxed_bottom_certainty_{p:02}' for p in TAILS), *(f'first_{w}' for w in WINDOWS))
CONTROLS = tuple(f'entropy_{kind}_{n:02}' for n in ETAS for kind in ('random', 'bottom'))
STRATA = ('all_wrong', 'all_correct', 'mixed_mv_win', 'mixed_agg_loss')


@dataclass(frozen=True)
class Ticket:
    slot: int
    answer: str
    correct: bool
    certainty: np.ndarray
    entropy: np.ndarray
    pre_boxed: int
    logprob: np.ndarray = None

    @property
    def tokens(self):
        return len(self.certainty)


def load_panel(root, panel, manifest):
    count, wanted_sha = PANELS[panel]
    if digest(manifest) != wanted_sha:
        raise ValueError(f'{panel} requires its hashed isolated MATH Level 5 export')
    export = read_json(manifest)
    if set(export) != {panel, 'provenance'}:
        raise ValueError(f'{panel} export must contain only the requested split')
    ids = [q['source_row_id'] for q in export[panel]]
    if len(ids) != count or len(set(ids)) != count:
        raise ValueError(f'{panel} export has missing or duplicate source IDs')
    panel_path = root/panel
    source = panel_path/'summary.json'
    summary = read_json(source)
    expected = {'status': 'COMPLETE', 'panel': panel, 'k': K, 'source_panel_sha256': wanted_sha,
                'formal_split_sha256': FORMAL_SPLIT_SHA, 'source_row_ids': ids}
    if any(summary.get(key) != value for key, value in expected.items()):
        raise ValueError(f'{panel} telemetry identity differs from the frozen panel')
    slots, maximum_mean_delta = {}, 0.
    for name, checksum in summary['receipt_sha256'].items():
        if Path(name).name != name or not name.endswith('.json'):
            raise ValueError(f'Invalid receipt filename in {panel}: {name}')
        path = panel_path/'receipts'/name
        if digest(path) != checksum:
            raise ValueError(f'Telemetry receipt SHA mismatch: {path}')
        for row in read_json(path)['rows']:
            q, slot, tokens = row['q'], row['slot'], row['tokens']
            if (any(type(value) is not int for value in (q, slot, tokens)) or not 0 <= q < count
                    or not 0 <= slot < K or tokens < 1 or row['source_row_id'] != ids[q] or (q, slot) in slots):
                raise ValueError(f'Duplicate or invalid {panel} ticket at {q}/{slot}')
            entropy, certainty, logprob = (np.asarray(row[f'{signal}_trace_fp32'], dtype=np.float64)
                                         for signal in ('entropy', 'certainty', 'chosen_raw_logprob'))
            if any(score.shape != (tokens,) or not np.isfinite(score).all() for score in (entropy, certainty, logprob)):
                raise ValueError(f'Predictor/committed token alignment failed at {panel} {q}/{slot}')
            if 'token_ids' in row and len(row['token_ids']) != tokens:
                raise ValueError(f'Committed token ID length differs at {panel} {q}/{slot}')
            if np.any(entropy < -1e-6) or np.any(certainty < -1e-6) or np.any(logprob > 1e-6):
                raise ValueError(f'Invalid raw entropy, certainty, or log-prob at {panel} {q}/{slot}')
            box = row['pre_boxed_step']
            if box is not None and (type(box) is not int or not 0 <= box <= tokens):
                raise ValueError(f'Invalid first box offset at {panel} {q}/{slot}')
            if 'pre_boxed_self_certainty' in row:
                old_mean = row['pre_boxed_self_certainty']
                if (old_mean is None) != (not box):
                    raise ValueError(f'Pre-box mean availability disagrees at {panel} {q}/{slot}')
                if box:
                    maximum_mean_delta = max(maximum_mean_delta, abs(float(certainty[:box].mean())-old_mean))
            key, right = row['normalized_key'], row['normalized_correct']
            if not isinstance(key, str) or type(right) is not bool or (not key and right):
                raise ValueError(f'Invalid normalized ballot or label at {panel} {q}/{slot}')
            slots[q, slot] = Ticket(slot, key, right, certainty, entropy, box, logprob)
    if len(slots) != count * K or sum(t.tokens for t in slots.values()) != summary['generated_tokens']:
        raise ValueError(f'{panel} must contain every complete question-by-slot pair')
    if maximum_mean_delta > .0001:
        raise ValueError(f'{panel} readout did not reproduce the native archived pre-box certainty mean')
    ledger = {'manifest_sha256': wanted_sha, 'summary_sha256': digest(source),
              'receipt_sha256': summary['receipt_sha256'], 'questions': count, 'k': K,
              'generated_tokens': summary['generated_tokens'], 'acquisition_gpu_wall_s': summary.get('gpu_wall_s'),
              'native_pre_box_mean_replay_max_abs_delta': maximum_mean_delta,
              'generation_seed': summary.get('generation_seed'), 'cohort_size': summary.get('cohort_size'),
              'acquisition_provenance_sha256': {name: digest(root/name) for name in ('contract.json','engine.json','smoke.json')
                                                 if (root/name).is_file()}}
    return {key: [slots[q, slot] for slot in range(K)] for q, key in enumerate(ids)}, ledger


def rolling_mean(signal, width):
    prefix = np.r_[0., np.cumsum(signal, dtype=np.float64)]
    return (prefix[width:] - prefix[:-width]) / width if len(signal) >= width else np.empty(0)


def readout_scores(trace, qid):
    pre = trace.certainty[:trace.pre_boxed] if trace.pre_boxed else np.empty(0)
    entropy = trace.entropy[:len(pre)]
    scores = {BASE: float(pre.mean()) if len(pre) else None, 'negative_length': -trace.tokens,
              'pre_boxed_mean_raw_logprob': float(trace.logprob[:len(pre)].mean())
              if len(pre) and trace.logprob is not None else None}
    for window in WINDOWS:
        scores[f'first_{window}'] = float(trace.certainty[:window].mean()) if trace.tokens >= window else None
        rolling = rolling_mean(pre, window)
        scores[f'pre_boxed_rolling_min_{window}'] = float(rolling.min()) if len(rolling) else None
    for pct in TAILS:
        take = ceil(len(pre) * pct / 100)
        scores[f'pre_boxed_bottom_certainty_{pct:02}'] = float(np.sort(pre)[:take].mean()) if take else None
    order = {'top': np.argsort(-entropy, kind='stable'), 'bottom': np.argsort(entropy, kind='stable')}
    for eta in ETAS:
        n = ceil(len(pre) * eta / 100)
        seed = int.from_bytes(sha256(f'thrift-turn35-entropy:{qid}:{trace.slot}:{eta}'.encode()).digest()[:8], 'big')
        indices = order | {'random': np.random.default_rng(seed).choice(len(pre), n, replace=False)}
        for kind, ranked in indices.items():
            scores[f'entropy_{kind}_{eta:02}'] = float(pre[ranked[:n]].mean()) if n else None
    return scores


def vote(rows, killed=()):
    survivors = [row for row in rows if row.slot not in killed and row.answer]
    labels = {}
    for row in survivors:
        if labels.setdefault(row.answer, row.correct) != row.correct:
            raise ValueError('Frozen normalized vote group contains inconsistent labels')
    counts = Counter(row.answer for row in survivors)
    winner = max(counts, key=counts.get, default='')
    return {'winner': winner, 'winner_correct': bool(labels.get(winner)), 'coverage': any(labels.values()),
            'valid_votes': len(survivors), 'all_abstain': not bool(survivors)}


def question_stratum(rows):
    flags = [row.correct for row in rows]
    if all(flags):
        return 'all_correct'
    if not any(flags):
        return 'all_wrong'
    return 'mixed_mv_win' if vote(rows)['winner_correct'] else 'mixed_agg_loss'


def distribution(values):
    items = list(values)
    if not items:
        return {'questions': 0, 'mean': None, 'question_bootstrap_95': None}
    return {'questions': len(items), 'mean': float(np.mean(items)),
            'question_bootstrap_95': bootstrap(items) if len(items) > 1 else None}


def comparable_aucs(tickets, rows, readers):
    flags = np.array([ticket.correct for ticket in tickets])
    by_reader = {reader: np.array([row[reader] for row in rows], dtype=float) for reader in readers}
    common = np.array([bool(ticket.answer) for ticket in tickets])
    for values in by_reader.values():
        common &= np.isfinite(values)
    if not (np.any(common & flags) and np.any(common & ~flags)):
        return {}
    return {reader: auc(values[common], flags[common]) for reader, values in by_reader.items()}


def choose_support_readouts(perq, candidates=CANDIDATES):
    shared = {key: row for key, row in perq.items() if all(name in row for name in candidates)}
    means = {name: float(np.mean([row[name] for row in shared.values()])) if shared else None for name in candidates}
    top = [name for name in candidates if name.startswith('entropy_top')]
    best = max(candidates, key=means.get) if shared else BASE
    best_eta = max(top, key=means.get) if shared else top[0]
    return {'selected_overall': best, 'selected_eta': best_eta, 'common_question_count': len(shared),
            'common_question_ids': list(shared), 'all_auc': means,
            'selection_metric': 'max question-macro AUROC in support full-bank mixed_agg_loss; '
                                'common finite valid-answer slots for all candidates; fixed list order breaks ties'}


def auc_row_summary(rows, readers):
    pair_q = {q: values for q, values in rows.items() if values}
    baseline = pair_q.values()
    result = {'question_ids': list(pair_q), 'per_question': pair_q}
    for name in readers:
        result[name] = distribution(values[name] for values in baseline)
        result[name]['delta_vs_mean'] = distribution(values[name]-values[BASE] for values in baseline)
    return result


def percentile_thresholds(bank):
    profiles = {}
    for width in WINDOWS:
        minima = [float(profile.min()) for rows in bank.values() for row in rows
                  if len(profile := rolling_mean(row.certainty[:-1], width))]
        if not minima:
            raise ValueError(f'No support traces survived a {width}-token minimum prefix')
        for tail in TAILS:
            key = f'w{width}_tail{tail:02}'
            profiles[key] = {'window': width, 'support_percentile': tail, 'support_eligible_tickets': len(minima),
                             'threshold': float(np.percentile(minima, tail))}
    return profiles


def prune_ticket(trace, width, threshold):
    """Return committed tokens spent at first strict crossing while decode is still live."""
    risk = rolling_mean(trace.certainty[:-1], width)
    hit = np.flatnonzero(risk < threshold)
    return int(hit[0]) + width if len(hit) else None


def matched_random(rows, count, width):
    eligible = [row.slot for row in rows if row.tokens > width]
    total = comb(len(eligible), count)
    accuracy, coverage = 0, 0
    for slots in combinations(eligible, count):
        outcome = vote(rows, slots)
        accuracy += outcome['winner_correct']
        coverage += outcome['coverage']
    return {'eligible_slots': eligible, 'subsets': total, 'expected_winner_correct': accuracy/total,
            'expected_coverage': coverage/total}


def prune_replay(bank, width, threshold):
    if width <= 0 or not np.isfinite(threshold):
        raise ValueError('Pruning requires a fixed positive width and finite threshold')
    perq = {}
    for q, rows in bank.items():
        stopped = {row.slot: stop for row in rows if (stop := prune_ticket(row, width, threshold)) is not None}
        original, after = vote(rows), vote(rows, stopped)
        used = sum(stopped.get(row.slot, row.tokens) for row in rows)
        total = sum(row.tokens for row in rows)
        perq[q] = {'baseline': original, 'pruned': after,
                   'stop_after': {str(slot): t for slot, t in stopped.items()},
                   'killed_correct_tickets': sum(row.slot in stopped and row.correct for row in rows),
                   'original_tokens': total, 'remaining_tokens': used, 'saved_tokens': total-used,
                   'matched_random': matched_random(rows, len(stopped), width)}
    values = list(perq.values())
    base_tokens = sum(row['original_tokens'] for row in values)
    saved = sum(row['saved_tokens'] for row in values)
    aggregate = {'question_count': len(values), 'baseline_tokens': base_tokens, 'saved_tokens': saved,
                 'token_saving_pct': 100 * saved / base_tokens, 'killed_tickets': sum(len(x['stop_after']) for x in values),
                 'killed_correct_tickets': sum(x['killed_correct_tickets'] for x in values),
                 'committed_stop_tokens': distribution(t for x in values for t in x['stop_after'].values()),
                 'all_abstain_baseline': sum(x['baseline']['all_abstain'] for x in values),
                 'all_abstain_pruned': sum(x['pruned']['all_abstain'] for x in values)}
    for key, label in [('winner_correct', 'winner'), ('coverage', 'coverage')]:
        baseline = [row['baseline'][key] for row in values]
        treated = [row['pruned'][key] for row in values]
        random = [row['matched_random'][f'expected_{key}'] for row in values]
        differences = [int(a)-int(b) for a, b in zip(treated, baseline)]
        aggregate |= {f'{label}_baseline_pct': 100 * float(np.mean(baseline)),
                      f'{label}_pruned_pct': 100 * float(np.mean(treated)),
                      f'{label}_delta_pp': distribution(100 * diff for diff in differences),
                      f'{label}_rescues': differences.count(1), f'{label}_losses': differences.count(-1),
                      f'{label}_matched_random_pct': 100 * float(np.mean(random)),
                      f'{label}_vs_matched_random_pp': distribution(100 * (a-b) for a, b in zip(treated, random))}
    aggregate['baseline_aggregation_loss_pp'] = aggregate['coverage_baseline_pct']-aggregate['winner_baseline_pct']
    aggregate['pruned_aggregation_loss_pp'] = aggregate['coverage_pruned_pct']-aggregate['winner_pruned_pct']
    return {'aggregate': aggregate, 'questions': perq}


def filter_question(rows, scores, readers, count, qid):
    eligible = [row.slot for row, fields in zip(rows, scores) if row.answer
                and all(fields[name] is not None and np.isfinite(fields[name]) for name in readers)]
    fields = {row.slot: value for row, value in zip(rows, scores)}
    ranked = {name: sorted(eligible, key=lambda slot: (fields[slot][name], -slot)) for name in readers}
    seed = int.from_bytes(sha256(f'thrift-turn35-filter-control:{qid}'.encode()).digest()[:8], 'big')
    ranked['seeded_random'] = np.random.default_rng(seed).permutation(eligible).tolist()
    return {'baseline': vote(rows), 'common_eligible_slots': eligible,
            'filtered': {name: vote(rows, set(order[:count])) | {'dropped': order[:count]}
                         for name, order in ranked.items()}}


def filter_replay(bank, scores, target, count, controls=FILTER_CONTROLS):
    """Drop whole archived ballots with common score availability, keeping slot order."""
    readers = tuple(dict.fromkeys((target, *controls)))
    if not 0 < count < K:
        raise ValueError('Whole-answer filtering must leave possible valid votes in K12')
    results = {q: filter_question(rows, scores[q], readers, count, q) for q, rows in bank.items()}
    summary = {}
    for reader in (*readers, 'seeded_random'):
        retained = [row['filtered'][reader] for row in results.values()]
        cell = {'removed_votes': sum(len(x['dropped']) for x in retained),
                'questions_changed_answer': sum(x['winner'] != row['baseline']['winner']
                    for x, row in zip(retained, results.values())),
                'all_abstain': sum(x['all_abstain'] for x in retained)}
        for score, label in [('winner_correct', 'winner'), ('coverage', 'coverage')]:
            observed = [x[score] for x in retained]
            baseline = [row['baseline'][score] for row in results.values()]
            delta = [int(a)-int(b) for a, b in zip(observed, baseline)]
            cell |= {f'{label}_pct': 100 * float(np.mean(observed)), f'{label}_baseline_pct': 100 * float(np.mean(baseline)),
                     f'{label}_vs_uniform_pp': distribution(100*x for x in delta),
                     f'{label}_rescues': delta.count(1), f'{label}_losses': delta.count(-1)}
            for control in (*readers, 'seeded_random'):
                reference = [row['filtered'][control][score] for row in results.values()]
                if control != reader:
                    cell[f'{label}_vs_{control}_pp'] = distribution(100*(int(a)-int(b))
                        for a, b in zip(observed, reference))
        cell['aggregation_loss_pp'] = cell['coverage_pct'] - cell['winner_pct']
        summary[reader] = cell
    return {'aggregate': summary, 'questions': results, 'target': target, 'requested_drop_count': count,
            'nominal_fraction': count/K, 'scope': 'All K12 trajectories already completed; no decode compute saved.'}


def choose_support_filter(bank, scores, candidates=CANDIDATES):
    comparisons = []
    for count in DISCARD_COUNTS:
        for name in candidates:
            readers = tuple(dict.fromkeys((name, *FILTER_CONTROLS)))
            results = [filter_question(rows, scores[q], readers, count, q) for q, rows in bank.items()]
            outcome = [row['filtered'][name] for row in results]
            comparisons.append({'score': name, 'drop': count,
                'winner_correct': sum(row['winner_correct'] for row in outcome),
                'coverage': sum(row['coverage'] for row in outcome),
                'removed_votes': sum(len(row['dropped']) for row in outcome)})
    best = max(comparisons, key=lambda x: (x['winner_correct'], x['coverage']))
    return {'selected': best, 'candidates': comparisons,
            'rule': 'Support winner count, then coverage, then fewer requested drops, then fixed score order.'}


def strata(bank):
    return {q: question_stratum(rows) for q, rows in bank.items()}


def contrast_detail(bank, scores, tags, target, alternatives):
    readers = tuple(dict.fromkeys((BASE, target, *alternatives)))
    groups = {tag: {} for tag in ('all_mixed', 'mixed_agg_loss', 'mixed_mv_win')}
    cross = {tag: defaultdict(list) for tag in ('mixed_agg_loss', 'mixed_mv_win')}
    for q, tickets in bank.items():
        tag = tags[q]
        if tag in cross:
            values = comparable_aucs(tickets, scores[q], readers)
            groups[tag][q] = groups['all_mixed'][q] = values
        for half in (0, 1):
            other = question_stratum(tickets[half::2])
            if other in cross:
                values = comparable_aucs(tickets[1-half::2], scores[q][1-half::2], readers)
                if values:
                    cross[other][q].append(values)
    output = {'same_bank': {tag: auc_row_summary(cells, readers) for tag, cells in groups.items()}}
    output['disjoint_slots'] = {tag: auc_row_summary({q: {name: float(np.mean([x[name] for x in values]))
               for name in readers} for q, values in cells.items()}, readers) for tag, cells in cross.items()}
    if alternatives:
        for table in output.values():
            for row in table.values():
                for name in alternatives:
                    row[target][f'delta_vs_{name}'] = distribution(pair[target]-pair[name]
                        for pair in row['per_question'].values())
    return output


def diagnostics(bank, scores, frozen):
    tags = strata(bank)
    variants = {name: contrast_detail(bank, scores, tags, name, ()) for name in (*CANDIDATES, *CONTROLS)}
    eta = frozen['selection']['selected_eta']
    suffix = eta.rsplit('_', 1)[-1]
    selected = contrast_detail(bank, scores, tags, eta,
              (f'entropy_random_{suffix}', f'entropy_bottom_{suffix}'))
    pooling = {q: vote(rows) for q, rows in bank.items()}
    selected_filter = frozen['whole_answer_filter']['selected']
    filter_target = selected_filter['score']
    filters = {name: {str(count): filter_replay(bank, scores, name, count) for count in DISCARD_COUNTS}
               for name in dict.fromkeys((filter_target, eta, BASE))}
    return {'question_count': len(bank), 'strata_counts': dict(Counter(tags.values())),
            'uniform_baseline': {'correct': sum(x['winner_correct'] for x in pooling.values()),
                'covered': sum(x['coverage'] for x in pooling.values()), 'questions': pooling},
            'features_by_question': {q: {'stratum': tags[q], 'slots': [{'slot': trace.slot,
                'normalized_key': trace.answer, 'normalized_correct': trace.correct, 'tokens': trace.tokens,
                'pre_boxed_step': trace.pre_boxed, 'scores': fields} for trace, fields in zip(bank[q], scores[q])]}
                for q in bank}, 'readouts': variants, 'selected_entropy_matched_controls': selected,
            'whole_answer_filter': {'selected': selected_filter, 'all_counts': filters},
            'pruning': {name: prune_replay(bank, profile['window'], profile['threshold'])
                        for name, profile in frozen['causal_pruning'].items()}}


def freeze_file(path, payload):
    if path.exists():
        if read_json(path) != payload:
            raise ValueError(f'Immutable report disagrees with archived {path.name}')
    else:
        atomic_json(path, payload)


def report_markdown(result):
    dev = result['dev']
    selected = result['support_frozen']['selection']
    def show(value):
        return f'{value:.3f}' if value is not None else '—'

    lines = ['# K12 token certainty and causal pruning', '',
             f"Development contains {dev['question_count']} frozen held-out MATH Level 5 questions.",
             f"Support-only selections were `{selected['selected_overall']}` and `{selected['selected_eta']}` "
             f"on {selected['common_question_count']} common aggregation-loss questions.", '',
             '## Within-question AUROC on aggregation-loss questions', '',
             '| Readout | Eligible questions | Baseline mean | Feature | Paired ∆ AUC [95% CI] |',
             '|---|---:|---:|---:|---:|']
    for name in CANDIDATES:
        cell = dev['readouts'][name]['same_bank']['mixed_agg_loss']
        delta = cell[name]['delta_vs_mean']
        interval = delta['question_bootstrap_95']
        ci = f" [{show(interval[0])}, {show(interval[1])}]" if interval else ''
        lines.append(f"| `{name}` | {delta['questions']} | {show(cell[BASE]['mean'])} | "
                     f"{show(cell[name]['mean'])} | {show(delta['mean'])}{ci} |")
    entropy = dev['selected_entropy_matched_controls']
    eta = selected['selected_eta']
    lines.extend(['', f'### Matched controls for `{eta}`', '',
                  '| Slots assigning loss stratum | Eligible questions | Baseline mean | High-entropy | Random | Low-entropy |',
                  '|---|---:|---:|---:|---:|---:|'])
    for scope, tab in entropy.items():
        cell = tab['mixed_agg_loss']
        matching = [name for name in cell if name.startswith(('entropy_random', 'entropy_bottom'))]
        means = [show(cell[name]['mean']) for name in (BASE, eta, *matching)]
        lines.append(f"| `{scope}` | {len(cell['question_ids'])} | {' | '.join(means)} |")
    lines.extend(['', '## Causal whole-ticket pruning replay', '',
                  '| Frozen policy | Tokens saved | Winner ∆ pp [95% CI] | Coverage ∆ pp [95% CI] | Killed / correct |',
                  '|---|---:|---:|---:|---:|'])
    for name, cell in dev['pruning'].items():
        a = cell['aggregate']
        cols = []
        for metric in ('winner_delta_pp', 'coverage_delta_pp'):
            delta = a[metric]
            lower, upper = delta['question_bootstrap_95']
            cols.append(f"{delta['mean']:+.2f} [{lower:+.2f}, {upper:+.2f}]")
        lines.append(f"| `{name}` | {a['token_saving_pct']:.2f}% | {cols[0]} | {cols[1]} | "
                     f"{a['killed_tickets']} / {a['killed_correct_tickets']} |")
    filter_data = dev['whole_answer_filter']
    target, drop = (filter_data['selected'][key] for key in ('score', 'drop'))
    filtering = filter_data['all_counts'][target][str(drop)]
    lines.extend(['', '## Whole-answer filtering after generation', '',
                  f'Support selected `{target}` and {drop} of 12 ballots per question before dev.', '',
                  '| Filter at same count | Accuracy | Coverage | Winner rescues / losses |',
                  '|---|---:|---:|---:|'])
    for name, row in filtering['aggregate'].items():
        lines.append(f"| `{name}` | {row['winner_pct']:.2f}% | {row['coverage_pct']:.2f}% | "
                     f"{row['winner_rescues']} / {row['winner_losses']} |")
    lines.extend(['', 'The JSON ledger includes same-token entropy controls, disjoint-slot strata and per-question '
                  'paired deltas. AUROC uses only nonempty normalized answers and paired finite scores within each '
                  'question. The strata use correctness labels for analysis.', '',
                  'Pruning checks the first strict crossing after its minimum prefix while a trace is alive. '
                  'It removes that entire ballot and never reallocates its saved tokens. The counterfactual '
                  'random control matches the number of excluded slots within each question. Reported savings '
                  'measure archived token counts. Acquisition timings are reported separately.', '',
                  'Whole-answer filtering drops the lowest-scoring completed ballots before plurality. '
                  'All filtering controls remove identical numbers of eligible slots per question. '
                  'Filtering operates after full generation, so it saves no generation tokens.', '',
                  'The entropy hypothesis concerns where a confidence signal is informative. These diagnostics '
                  'test association and archived replay, with no intervention on token probabilities.'])
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=HERE/'gpu_runs/method_sprint/bks/token_telemetry_turn35')
    parser.add_argument('--support-manifest', type=Path, default=HERE/'math_l5_support120.json')
    parser.add_argument('--dev-manifest', type=Path, default=HERE/'math_l5_dev64.json')
    parser.add_argument('--out', type=Path, default=HERE/'gpu_runs/method_sprint/turn35_tracka')
    parser.add_argument('--support-only', action='store_true')
    args = parser.parse_args()
    if args.source.resolve() == args.out.resolve() or 'locked_turn29' in args.out.resolve().parts:
        raise ValueError('The Turn35 report directory must be isolated from the acquisition and locked run')
    support, support_source = load_panel(args.source, 'support', args.support_manifest)
    support_scores = {q: [readout_scores(row, q) for row in rows] for q, rows in support.items()}
    support_strata = strata(support)
    candidate_scores = {q: comparable_aucs(support[q], support_scores[q], CANDIDATES)
                        for q, tag in support_strata.items() if tag == 'mixed_agg_loss'}
    frozen = {'status': 'FROZEN_SUPPORT_ONLY', 'support': support_source,
              'analysis_code_sha256': digest(__file__), 'selection': choose_support_readouts(candidate_scores),
              'causal_pruning': percentile_thresholds(support), 'support_strata': dict(Counter(support_strata.values())),
              'whole_answer_filter': choose_support_filter(support, support_scores),
              'candidate_order': list(CANDIDATES), 'calibration_uses_dev': False, 'locked_any_access': False,
              'stop_rule': 'First rolling raw certainty mean below threshold on a committed live decode prefix, '
                           'without consulting pre-boxed offsets or answer text. No token reallocation.'}
    freeze_file(args.out/'support_frozen.json', frozen)
    if args.support_only:
        return
    dev, dev_source = load_panel(args.source, 'dev', args.dev_manifest)
    if set(dev) & set(support):
        raise ValueError('Support and dev acquisition overlap')
    dev_scores = {q: [readout_scores(row, q) for row in rows] for q, rows in dev.items()}
    result = {'status': 'COMPLETE', 'scope': 'MATH L5 Qwen K12 support/dev; offline-only', 'support_frozen': frozen,
              'calibration_sha256': digest(args.out/'support_frozen.json'), 'dev_source': dev_source,
              'support': diagnostics(support, support_scores, frozen), 'dev': diagnostics(dev, dev_scores, frozen)}
    freeze_file(args.out/'summary.json', result)
    note = args.out/'summary.md'
    summary = report_markdown(result)
    if note.exists() and note.read_text() != summary:
        raise ValueError('Immutable Markdown report differs from the frozen ledger')
    if not note.exists():
        temp = note.with_suffix('.tmp')
        temp.write_text(summary)
        temp.replace(note)


if __name__ == '__main__':
    main()
