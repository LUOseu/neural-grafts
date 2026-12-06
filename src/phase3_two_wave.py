#!/usr/bin/env python3
"""Compare a flat draw and a gated two-wave union with the same Tandem-10 service."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from decimal import Decimal
import fcntl
from math import comb
from pathlib import Path
import time

import numpy as np

from formal_discovery import Runtime, atomic_json, candidates, digest, rank, read_json
from formal_serving import _expert_arm, compare, evaluate as serve
from weighted_vote_replay import tandem_order


SCHEMA_VERSION = 2
K = 10


@dataclass(frozen=True)
class TrialConfig:
    seed: int
    wave1: int
    wave2: int
    max_tokens: int
    min_gain_pp: float = 0.0
    gate_alpha: float | None = None
    ingress_batch: int = 16


class DenseWaveRuntime:
    """Replay an ordered list of dense BF16 additions, then restore a GPU snapshot."""

    def __init__(self, runtime):
        self.runtime = runtime

    def generate_model(self, split, terms, assignments, *, stream=0):
        try:
            for seed, sigma in terms:
                self.runtime.rpc('perturb_self_weights', seed, sigma, False)
            return self.runtime.generate(split, assignments, stream=stream)
        finally:
            if terms:
                restored = self.runtime.rpc('ts_restore_base')
                if restored['restored'] != self.runtime.snapshot['n_tensors']:
                    raise RuntimeError('Exact restore did not cover the full frozen base')


def validate(split, config):
    if min(config.wave1, config.wave2, config.max_tokens, config.ingress_batch) < 1 or not 0 <= config.min_gain_pp <= 100:
        raise ValueError('Positive wave sizes, token cap, ingress and a valid gain threshold are required')
    if config.wave1 + config.wave2 < K:
        raise ValueError('Each pool must contain at least ten candidates for Tandem-10')
    if config.gate_alpha is not None and not 0 < config.gate_alpha <= 1:
        raise ValueError('Gate alpha must lie in (0, 1]')
    seen = set()
    for panel in ('support', 'dev', 'test'):
        if not split[panel]:
            raise ValueError(f'Empty {panel} panel')
        for row in split[panel]:
            key = tuple(sorted(Decimal(str(x)) for x in row['numbers'])), Decimal(str(row['target']))
            if key in seen:
                raise ValueError(f'Duplicate or overlapping question in {panel}')
            seen.add(key)


def validate_rows(rows, assignments, max_tokens):
    if [(r['member'], r['q']) for r in rows] != assignments:
        raise ValueError('Incomplete or out-of-order candidate ballots')
    if any(not 0 <= r['tokens'] <= max_tokens or r['prompt_tokens'] < 0 for r in rows):
        raise ValueError('Token ledger does not respect the trial budget')


def measured(runtime, split, config, out, phase, panel, terms):
    path = out / 'records' / f'{phase}.json'
    expected = {'panel': panel, 'terms': [list(t) for t in terms]}
    assignments = [(0, q) for q in range(len(split[panel]))]
    if path.exists():
        cached = read_json(path)
        if any(cached.get(key) != value for key, value in expected.items()):
            raise ValueError(f'Checkpoint contract differs at {path}')
        validate_rows(cached['rows'], assignments, config.max_tokens)
        return cached
    start = time.perf_counter()
    rows = runtime.generate_model(panel, terms, assignments)
    elapsed = time.perf_counter() - start
    validate_rows(rows, assignments, config.max_tokens)
    record = expected | {'record': phase, 'rows': rows, 'wall_s': elapsed, 'allocated_gpu_s': elapsed}
    atomic_json(path, record)
    atomic_json(out / 'progress.json', {'status': 'RUNNING', 'last_record': phase,
                                       'completed_records': len(list(path.parent.glob('*.json')))})
    print(f'{phase} completed {len(rows)} ballots in {elapsed:.2f}s', flush=True)
    return record


def terms_of(record):
    return tuple(tuple(term) for term in record['terms'])


def accuracy(record):
    return sum(bool(row['correct']) for row in record['rows']) / len(record['rows'])


def paired(reference, challenger):
    left, right = reference['rows'], challenger['rows']
    assert [row['q'] for row in left] == [row['q'] for row in right]
    wins = sum(not a['correct'] and bool(b['correct']) for a, b in zip(left, right))
    losses = sum(bool(a['correct']) and not b['correct'] for a, b in zip(left, right))
    discordant = wins + losses
    p = sum(comb(discordant, n) for n in range(wins, discordant + 1)) / 2 ** discordant
    return {'questions': len(left), 'wins': wins, 'losses': losses, 'delta_pp': 100 * (wins - losses) / len(left),
            'paired_exact_one_sided_p': p, 'paired_exact_two_sided_p': min(1.0, 2 * min(
                p, sum(comb(discordant, n) for n in range(wins + 1)) / 2 ** discordant))}


def gate(incumbent, challenger, config):
    contrast = paired(incumbent, challenger)
    accept = (contrast['wins'] > contrast['losses'] and contrast['delta_pp'] >= config.min_gain_pp
              and (config.gate_alpha is None or contrast['paired_exact_one_sided_p'] <= config.gate_alpha))
    elected = challenger if accept else incumbent
    return elected, contrast | {'accepted': accept, 'before': accuracy(incumbent),
                                'challenger_accuracy': accuracy(challenger), 'after': accuracy(elected),
                                'incumbent_record': incumbent['record'], 'challenger_record': challenger['record'],
                                'elected_record': elected['record']}


def ledger(records, max_tokens):
    pairs = sum(len(r['rows']) for r in records)
    return {'pairs': pairs, 'generated_token_ceiling': pairs * max_tokens,
            'generated_tokens': sum(x['tokens'] for r in records for x in r['rows']),
            'prompt_tokens': sum(x['prompt_tokens'] for r in records for x in r['rows']),
            'allocated_gpu_s': sum(r['allocated_gpu_s'] for r in records)}


def run_trial(runtime, split, config, out, backend=None):
    validate(split, config)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'trial.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run_locked(runtime, split, config, out, backend, 'mock')


def write_or_verify(path, data):
    if path.exists():
        if read_json(path) != data:
            raise ValueError(f'Resume contract differs at {path}')
    else:
        atomic_json(path, data)


def trial_contract(split, config, backend, evidence_kind):
    return {'schema_version': SCHEMA_VERSION, 'evidence_kind': evidence_kind, 'configuration': asdict(config),
            'backend': backend, 'split': split, 'runner_sha256': digest(__file__),
            'serving_sha256': digest(Path(__file__).with_name('formal_serving.py')),
            'vote_policy_sha256': digest(Path(__file__).with_name('weighted_vote_replay.py'))}


def ranked_pool(draws, records):
    observed = {draw['id']: record for draw, record in zip(draws, records)}
    ordered = rank(draws, {cid: record['rows'] for cid, record in observed.items()})
    return [draw | {'terms': observed[draw['id']]['terms'], 'support_record': observed[draw['id']]['record'],
                    'correct': [bool(row['correct']) for row in observed[draw['id']]['rows']]}
            for draw in ordered]


class FrozenEnsembleRuntime:
    """Map each formal-serving draw to its ordered, possibly composed perturbation."""

    def __init__(self, runtime, pool, max_tokens):
        self.runtime = runtime
        self.max_tokens = max_tokens
        self.terms = {(entry['seed'], entry['sigma']): terms_of(entry) for entry in pool}

    def generate(self, split_name, assignments, temperature, perturbation, stream):
        if temperature != 0.0:
            raise ValueError('Weight experts must use greedy decoding')
        rows = self.runtime.generate_model(split_name, self.terms[perturbation], assignments, stream=stream)
        validate_rows(rows, assignments, self.max_tokens)
        return rows


def check_zero_flip(record, arm_name, test_size):
    audit = record['vote_identity']
    if not audit['checked'] or audit['flips'] != 0 or record['k'] != K or len(record['questions']) != test_size:
        raise RuntimeError(f'{arm_name} has an incomplete or nonzero-flip audit')
    if not all(type(weight) is int and weight > 0 for weight in record['weight_mass']):
        raise ValueError('Expected strictly positive integer weights')
    tickets = [(r['q'], r['member']) for r in record['decoded_rows'] + audit['audit_rows']]
    if len(tickets) != test_size * K or set(tickets) != {(q, slot) for q in range(test_size) for slot in range(K)}:
        raise ValueError(f'{arm_name} lacks a complete fixed ballot stream')


def serve_frozen(runtime, pool, vote_arm, split, config, out):
    path = out / 'serving' / f'{vote_arm.name}.json'
    resumed = path.exists()
    record = (read_json(path) if resumed else serve(FrozenEnsembleRuntime(runtime, pool, config.max_tokens), 'test',
              vote_arm, ingress=config.ingress_batch, stream=2, audit=True, question_count=len(split['test'])))
    if not resumed:
        # Keep the ledger of a failed certificate available for diagnosis.
        atomic_json(path, record)
    if (record['voter_ids'] != list(vote_arm.voter_ids) or record['weight_mass'] != list(vote_arm.weights)
            or record['fixed_tie_priority'] != list(vote_arm.priority)):
        raise ValueError(f'Frozen ensemble differs from serving checkpoint at {path}')
    check_zero_flip(record, vote_arm.name, len(split['test']))
    concise = {key: value for key, value in record.items() if key not in ('decoded_rows', 'questions', 'vote_identity')}
    concise['vote_identity'] = {key: value for key, value in record['vote_identity'].items() if key != 'audit_rows'}
    return record, concise | {'record': str(path.relative_to(out))}


def completed_summary(path, evidence_kind):
    result = read_json(path)
    if (result.get('schema_version'), result.get('evidence_kind'), result.get('status')) != (
            SCHEMA_VERSION, evidence_kind, 'COMPLETE'):
        raise ValueError(f'Unexpected summary status at {path}')
    for name in ('static', 'adaptive'):
        arm = result['arms'][name]
        raw = read_json(path.parent / 'serving' / f'{name}_tandem10_exact.json')
        check_zero_flip(raw, name, arm['terminal_test']['pairs'])
    progress_path = path.with_name('progress.json')
    if not progress_path.exists() or read_json(progress_path).get('status') != 'COMPLETE':
        atomic_json(progress_path, {'status': 'COMPLETE'})
    return result


def run_locked(runtime, split, config, out, backend, evidence_kind, *, perturbation_scope=None):
    write_or_verify(out / 'contract.json', trial_contract(split, config, backend, evidence_kind))
    result_path = out / 'summary.json'
    if result_path.exists():
        return completed_summary(result_path, evidence_kind)

    def evaluate(phase, panel, terms=()):
        return measured(runtime, split, config, out, phase, panel, terms)

    def scout(prefix, center, pool):
        return [evaluate(f'{prefix}_{item["id"]:04d}', 'support', center + ((item['seed'], item['sigma']),))
                for item in pool]

    draws = candidates(config.wave1 + config.wave2, config.seed)
    first_draws, second_draws = draws[:config.wave1], draws[config.wave1:]
    wave1_records = scout('shared_w1', (), first_draws)
    base_dev = evaluate('shared_gate_base', 'dev')
    best1 = terms_of(ranked_pool(first_draws, wave1_records)[0])
    challenger1 = evaluate('shared_gate_w1', 'dev', best1)
    entrant, decision1 = gate(base_dev, challenger1, config)
    shared = [*wave1_records, base_dev]

    arms, pools, vote_arms, selection = {}, {}, {}, {}
    physical_offline = list(shared)
    for name, center in (('static', ()), ('adaptive', terms_of(entrant))):
        wave2_records = scout(f'{name}_w2', center, second_draws)
        pool = ranked_pool(draws, [*wave1_records, *wave2_records])
        if name == 'static':
            # The entire static pool is drawn from the same base, before either dev comparison.
            static1, static2 = (evaluate(f'static_gate_rank{i}', 'dev', terms_of(candidate))
                                for i, candidate in enumerate(pool[:2], 1))
            incumbent, first_gate = gate(base_dev, static1, config)
            challenger2 = static2
            own = [*wave2_records, static1, static2]
        else:
            incumbent, first_gate = entrant, decision1
            best2 = terms_of(ranked_pool(second_draws, wave2_records)[0])
            challenger2 = evaluate('adaptive_gate_w2', 'dev', best2)
            own = [*wave2_records, challenger1, challenger2]
        winner, second_gate = gate(incumbent, challenger2, config)
        physical_offline.extend(own)
        budget = ledger([*shared, *own], config.max_tokens)
        budget.update({'gate_pairs': 3 * len(split['dev']),
                       'support_pairs': (config.wave1 + config.wave2) * len(split['support'])})
        history = [accuracy(base_dev), accuracy(incumbent), accuracy(winner)]
        assert history == sorted(history)
        pool_path = out / 'pools' / f'{name}.json'
        write_or_verify(pool_path, {'candidates': pool})
        # Preserve formal-serving tie priority: restore support-rank order after greedy selection.
        matrix = np.array([entry['correct'] for entry in pool], dtype=bool)
        roster = [pool[index] for index in sorted(tandem_order(matrix, K).tolist())]
        vote_arm = _expert_arm(f'{name}_tandem10_exact', roster, 'softmax')
        pools[name], vote_arms[name] = pool, vote_arm
        arms[name] = {'center_terms': center, 'terminal_terms': terms_of(winner),
                      'gate_accuracy_history': history, 'gates': [first_gate, second_gate], 'offline': budget,
                      'pool_size': len(pool), 'pool_record': str(pool_path.relative_to(out))}
        selection[name] = {'terminal_terms': winner['terms'], 'pool_sha256': digest(pool_path),
                           'tandem10': {'voter_ids': list(vote_arm.voter_ids), 'weight_mass': list(vote_arm.weights),
                                        'fixed_tie_priority': list(vote_arm.priority)}}

    # Persist all S matrices and both rosters before a single held-out question is generated.
    write_or_verify(out / 'frozen_selection.json', selection)
    tests, ensembles = {}, {}
    for name, arm in arms.items():
        record = evaluate(f'{name}_terminal_test', 'test', arm['terminal_terms'])
        tests[name] = record
        arm['terminal_test'] = ledger([record], config.max_tokens) | {'accuracy': accuracy(record),
                                                                    'record': record['record'], 'k': 1}
        ensembles[name], arm['tandem10_exact'] = serve_frozen(runtime, pools[name], vote_arms[name], split, config, out)
    assert arms['static']['offline']['pairs'] == arms['adaptive']['offline']['pairs']
    contrast = compare('static', ensembles['static'], arms['static']['offline']['allocated_gpu_s'], 'adaptive',
                       ensembles['adaptive'], arms['adaptive']['offline']['allocated_gpu_s'], margin=1.)
    contrast |= paired({'rows': ensembles['static']['questions']}, {'rows': ensembles['adaptive']['questions']})
    physical = {'offline_pairs': sum(len(r['rows']) for r in physical_offline),
                'offline': ledger(physical_offline, config.max_tokens),
                'test': ledger(tests.values(), config.max_tokens),
                'tandem10_online': ledger([{'rows': r['decoded_rows'], 'allocated_gpu_s': r['allocated_one_gpu_s']}
                                           for r in ensembles.values()], config.max_tokens),
                'tandem10_audit': ledger([{'rows': r['vote_identity']['audit_rows'],
                                            'allocated_gpu_s': r['vote_identity']['audit_seconds']}
                                           for r in ensembles.values()], config.max_tokens)}
    result = {'status': 'COMPLETE', 'schema_version': SCHEMA_VERSION, 'evidence_kind': evidence_kind,
              'seed': config.seed, 'arms': arms, 'physical': physical,
              'test_adaptive_minus_static': paired(tests['static'], tests['adaptive']),
              'test_tandem10_adaptive_minus_static': contrast,
              'budget_scope': 'Matched offline pairs including all gates and matched decode-token ceiling. '
                              'Observed tokens and occupied GPU-s are measured outcomes. Setup is separate.',
              'gate_scope': 'Dev gates control the adaptive center and K=1 anchor; the two-wave union retains all candidates. '
                            'No test monotonicity guarantee.',
              'perturbation_scope': perturbation_scope or
              'Wave-2 terms are replayed as ordered BF16 additions to the exact base snapshot.'}
    atomic_json(result_path, result)
    atomic_json(out / 'progress.json', {'status': 'COMPLETE'})
    return read_json(result_path)


def main():
    top = argparse.ArgumentParser(description=__doc__)
    parser = top.add_subparsers(dest='mode', required=True).add_parser('run')
    parser.add_argument('--contract', type=Path, required=True)
    parser.add_argument('--split', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--wave1', type=int, default=32)
    parser.add_argument('--wave2', type=int, default=32)
    parser.add_argument('--min-gain-pp', type=float, default=0.0)
    parser.add_argument('--gate-alpha', type=float)
    parser.add_argument('--ingress-batch', type=int, default=16)
    args = top.parse_args()
    contract, split = read_json(args.contract), read_json(args.split)
    config = TrialConfig(args.seed, args.wave1, args.wave2, contract['max_tokens'], args.min_gain_pp, args.gate_alpha,
                         args.ingress_batch)
    validate(split, config)
    checkout, model = Path(contract['official_checkout']), Path(contract['model'])
    for key, path in (('model_config_sha256', model / 'config.json'),
                      ('worker_sha256', checkout / 'utils/worker_extn.py'),
                      ('handler_sha256', checkout / 'data_handlers/countdown.py')):
        if digest(path) != contract[key]:
            raise ValueError(f'Source runtime contract mismatch for {path}')
    backend = contract | {'formal_discovery_runtime_sha256': digest(Path(__file__).with_name('formal_discovery.py'))}
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'trial.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_or_verify(args.out / 'contract.json', trial_contract(split, config, backend, 'gpu_measurement'))
        result_path = args.out / 'summary.json'
        if not result_path.exists():
            runtime = Runtime(contract | {'seed': config.seed}, split)
            atomic_json(args.out / f'setup_{time.time_ns()}.json', {'setup_s': runtime.setup_s, 'gpu_count': 1})
            run_locked(DenseWaveRuntime(runtime), split, config, args.out, backend, 'gpu_measurement')
        else:
            completed_summary(result_path, 'gpu_measurement')
    print('PHASE3_TWO_WAVE_DONE', flush=True)


if __name__ == '__main__':
    main()
