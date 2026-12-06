#!/usr/bin/env python3
"""Run a gated flat-vs-two-wave rank-8 trial and a paired 10×2 serving extension."""

import argparse
from dataclasses import dataclass, replace
import fcntl
import hashlib
import json
from pathlib import Path
import tempfile
import time

import numpy as np

from formal_discovery import atomic_json, digest, read_json
from formal_lora_runtime import LoRARuntime
from formal_serving import Arm, _expert_arm, evaluate
from phase3_two_wave import TrialConfig, paired, run_locked, terms_of, trial_contract, validate, write_or_verify
from speclr_smoke import draw_spec, save_adapter


@dataclass(frozen=True)
class ExactSum:
    down: np.ndarray
    up: np.ndarray

    def peft_tensors(self, sign):
        if sign != 1:
            raise ValueError('Signs must be represented in the joined factors')
        return self.down, self.up


def normalized_terms(terms):
    result = tuple((int(seed), float(rms)) for seed, rms in terms)
    if len(result) > 3 or any(not np.isfinite(rms) or rms <= 0 for _, rms in result):
        raise ValueError('Only up to three valid rank-8 deltas can be composed')
    return result


def composition_tensors(name, shape, terms, family):
    components = [draw_spec(name, shape, 8, family, seed, rms).peft_tensors(1)
                  for seed, rms in normalized_terms(terms)]
    if not components:
        raise ValueError('The immutable base does not have an adapter')
    down, up = zip(*components)
    return np.concatenate(down, axis=0), np.concatenate(up, axis=1)


class MigrationRuntime(LoRARuntime):
    def adapter_request(self, perturbation):
        if perturbation is None:
            return None
        # Candidate and incumbent wrappers both pass tuples of (seed, RMS) terms here.
        terms = normalized_terms(perturbation)
        if len(terms) == 1:
            return super().adapter_request(terms[0])
        if not terms:
            return None
        rank = 8 * len(terms)
        spec = {'terms': [list(term) for term in terms], 'component_rank': 8, 'rank': rank,
                'family': self.contract['family'], 'layer_fraction': self.contract['layer_fraction'],
                'model': self.contract['model'], 'model_config_sha256': self.contract['model_config_sha256']}
        key = 'sum_' + hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:20]
        if key in self._requests:
            return self._requests[key]
        path = self.adapter_dir / key
        if not path.exists():
            factors = {name: ExactSum(*composition_tensors(name, shape, terms, spec['family']))
                       for name, shape in self.projection_shapes().items()}
            with tempfile.TemporaryDirectory(dir=self.adapter_dir, prefix='.compose-') as directory:
                temporary = Path(directory) / key
                save_adapter(temporary, self.contract['model'], rank, factors, 1)
                atomic_json(temporary / 'thrift_adapter.json', spec)
                temporary.rename(path)
        if not (path / 'adapter_model.safetensors').is_file() or read_json(path / 'thrift_adapter.json') != spec:
            raise ValueError(f'Incomplete or mismatched composed adapter {path}')
        request = self.request(key, len(self._requests) + 1, str(path))
        self._requests[key] = request
        return request

    def generate_model(self, split, terms, assignments, *, stream=0):
        return self.generate(split, assignments, perturbation=normalized_terms(terms) or None, stream=stream)


class SampledCommitteeRuntime:
    def __init__(self, runtime, pool):
        self.runtime = runtime
        self.split = runtime.split
        self.terms = {(m['seed'], m['sigma']): terms_of(m) for m in pool}

    def generate(self, split_name, assignments, temperature, perturbation, stream):
        return self.runtime.generate(split_name, assignments, temperature=temperature, stream=stream,
                                     perturbation=self.terms[perturbation])


def scheduled_waves(first, second, third):
    if min(first, second) < 1 or third < 0:
        raise ValueError('First and second waves must be nonempty')
    return (first, second, third) if third else (first, second)


def sampled_arm(arm, temperature):
    return replace(arm, name=arm.name + '_warm', temperature=temperature)


def repeated_arm(vote_arm, temp):
    return Arm(vote_arm.name + '_x2', tuple(member for member in vote_arm.voters for _ in range(2)),
               tuple(weight for weight in vote_arm.weights for _ in range(2)),
               tuple(2 * i + draw for i in vote_arm.priority for draw in range(2)), temp, 1,
               tuple(f'{voter}/draw{draw}' for voter in vote_arm.voter_ids for draw in range(2)))


def sampled_receipt(runtime, out, name, selection, pool, config, temperature):
    receipt_path = out / 'serving' / f'{name}_tandem10x2_exact.json'
    ordered = {row['id']: row for row in pool}
    roster = [ordered[entry] for entry in sorted(selection['voter_ids'], key=list(ordered).index)]
    greedy_arm = _expert_arm(f'{name}_tandem10_exact', roster, 'softmax')
    if (list(greedy_arm.voter_ids), list(greedy_arm.weights), list(greedy_arm.priority)) != (
            selection['voter_ids'], selection['weight_mass'], selection['fixed_tie_priority']):
        raise ValueError('Sampled extension does not match the frozen greedy roster')
    arm = repeated_arm(greedy_arm, temperature)
    if not receipt_path.exists():
        result = evaluate(SampledCommitteeRuntime(runtime, pool), 'test', arm, ingress=config.ingress_batch,
                          stream=78, audit=True, question_count=len(runtime.split['test']))
        atomic_json(receipt_path, result)
    result = read_json(receipt_path)
    ids = [(row['q'], row['member']) for row in result['decoded_rows'] + result['vote_identity']['audit_rows']]
    expected = {(q, member) for q in range(len(runtime.split['test'])) for member in range(len(arm.voters))}
    if (len(ids) != len(expected) or set(ids) != expected or result['k'] != len(arm.voters)
            or result['voter_ids'] != list(arm.voter_ids) or result['weight_mass'] != list(arm.weights)
            or result['fixed_tie_priority'] != list(arm.priority) or result['temperature'] != temperature
            or not result['vote_identity']['checked'] or result['vote_identity']['flips']):
        raise ValueError('Incomplete sampled portion or nonzero flips')
    return result


def validate_gate(path):
    milestones = read_json(path)
    two_wave = milestones.get('two_wave', {})
    gate = two_wave.get('migration_gate') or {}
    try:
        adaptive_count = two_wave['aligned_rescue']['adaptive']['winner_novel_rescue_count']
    except KeyError:
        adaptive_count = 0
    if (gate.get('eligible') is not True or not two_wave.get('summary_sha256')
            or not gate.get('center_moved') or gate.get('adaptive_minus_static_pp', 0) <= 0 or adaptive_count <= 0):
        raise ValueError('Migration launch requires a moved center, positive dense 2-Wave accuracy gain and winning novel rescue')
    return gate | {'dense_summary_sha256': two_wave['summary_sha256'], 'adaptive_winner_novel_rescues': adaptive_count,
                   'archived_base_k50_sha256': milestones['archived_base_k50_sha256'],
                   'split_sha256': milestones['split_sha256']}


def baseline_results(source, split_path, split):
    settings = read_json(source / 'serving/settings.json')
    if (settings['split_sha256'] != digest(source / 'split.json')
            or read_json(source / 'split.json') != read_json(split_path)):
        raise ValueError('Historical Base K=50 must use exactly the same frozen questions')
    path = source / 'serving/base_k50_batched.json'
    reference = read_json(path)
    ballots = reference['decoded_rows'] + reference['vote_identity']['audit_rows']
    expected = {(q, member) for q in range(len(split['test'])) for member in range(50)}
    keys = [(r['q'], r['member']) for r in ballots]
    if reference['k'] != 50 or len(keys) != len(expected) or set(keys) != expected:
        raise ValueError('Expected the complete 50-vote frozen base ballot stream')
    no_hits = set(range(len(split['test']))) - {r['q'] for r in ballots if r['correct']}
    return reference['questions'], no_hits, digest(path)


def novel(rows, no_hits):
    wins = sorted(r['q'] for r in rows if r['q'] in no_hits and r['correct'])
    coverage = sorted(r['q'] for r in rows if r['q'] in no_hits and r['full_answer_coverage'])
    return {'base_zero_hit_questions': len(no_hits), 'winner_rescue_qids': wins, 'coverage_rescue_qids': coverage,
            'winner_rescue_pct': 100 * len(wins) / len(no_hits) if no_hits else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--contract', type=Path, required=True)
    parser.add_argument('--split', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--gate', type=Path, required=True)
    parser.add_argument('--base-source', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=7351)
    parser.add_argument('--wave1', type=int, default=32)
    parser.add_argument('--wave2', type=int, default=32)
    args = parser.parse_args()
    gate = validate_gate(args.gate)
    contract, split = read_json(args.contract), read_json(args.split)
    config = TrialConfig(args.seed, args.wave1, args.wave2, contract['max_tokens'])
    validate(split, config)
    if contract['rank'] != 8 or contract['task'] != 'countdown':
        raise ValueError('Expected the BKS rank-8 Countdown discovery contract')
    checkout, model = Path(contract['official_checkout']), Path(contract['model'])
    if digest(model / 'config.json') != contract['model_config_sha256'] or digest(checkout / 'data_handlers/countdown.py') != contract['handler_sha256']:
        raise ValueError('Local model or judge does not match the BKS contract')
    baseline, no_hits, base_sha = baseline_results(args.base_source, args.split, split)
    if base_sha != gate['archived_base_k50_sha256'] or digest(args.split) != gate['split_sha256']:
        raise ValueError('Gate attests to a different frozen split or Base K=50 ballot stream')
    args.out.mkdir(parents=True, exist_ok=True)
    backend = contract | {'seed': config.seed, 'max_lora_rank': 16, 'adapter_dir': str(args.out.resolve() / 'adapters'),
                          'migration_runner_sha256': digest(__file__), 'launch_gate_sha256': digest(args.gate),
                          'base_reference_sha256': base_sha, 'two_draw_temperature': .3}
    with (args.out / 'trial.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_or_verify(args.out / 'contract.json', trial_contract(split, config, backend, 'gpu_measurement'))
        runtime = MigrationRuntime(backend, split)
        atomic_json(args.out / f'setup_{time.time_ns()}.json', {'setup_s': runtime.setup_s, 'gpu_count': 1})
        greedy = run_locked(runtime, split, config, args.out, backend, 'gpu_measurement',
                            perturbation_scope='Frozen rank-8 incumbent plus rank-8 draw using joined factors with rank at most 16. No merge into base.')
        selection = read_json(args.out / 'frozen_selection.json')
        results, pairs = {}, {}
        for name in ('static', 'adaptive'):
            pool = read_json(args.out / 'pools' / f'{name}.json')['candidates']
            result = sampled_receipt(runtime, args.out, name, selection[name]['tandem10'], pool, config, .3)
            rows = result['questions']
            results[name] = {'novel_rescue': novel(rows, no_hits), 'vs_archived_base': paired({'rows': baseline}, {'rows': rows}),
                             'accuracy_pct': result['accuracy_pct'], 'mean_calls': result['mean_calls'],
                             'allocated_one_gpu_s': result['allocated_one_gpu_s'], 'generated_tokens': result['generated_tokens']}
            pairs[name] = rows
        atomic_json(args.out / 'sampled_summary.json', {'status': 'COMPLETE', 'evidence_kind': 'gpu_measurement',
                    'launch_gate': gate, 'k': 20, 'two_draw_temperature': .3, 'arms': results,
                    'offline_pairs_each': greedy['arms']['static']['offline']['pairs'],
                    'adaptive_minus_static': paired({'rows': pairs['static']}, {'rows': pairs['adaptive']}),
                    'frozen_base_verification': runtime.verify_base(),
                    'base_reference': {'type': 'archived fixed Base K=50 ballot stream', 'sha256': base_sha}})


if __name__ == '__main__':
    main()
