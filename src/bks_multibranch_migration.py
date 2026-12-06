#!/usr/bin/env python3
"""Run paired rank-8 center migration on two GPUs with a dev-only third-wave trigger."""

import argparse
import fcntl
from pathlib import Path
import time

import numpy as np

from blackbox_factorial import paired
from formal_discovery import atomic_json, candidates, digest, read_json
from formal_serving import _expert_arm, evaluate
from lowrank_center_migration import MigrationRuntime, SampledCommitteeRuntime, baseline_results, novel, sampled_arm, scheduled_waves
from phase3_two_wave import TrialConfig, gate, ledger, measured, ranked_pool, terms_of, validate, validate_rows, write_or_verify
from weighted_vote_replay import tandem_order


HERE = Path(__file__).resolve().parent
BRANCHES = ('adaptive', 'static')


def wait_json(path, timeout=24 * 3600):
    start = time.monotonic()
    while not path.is_file():
        if time.monotonic() - start > timeout:
            raise TimeoutError(f'Missing required branch checkpoint: {path}')
        time.sleep(10)
    return read_json(path)


def scout(runtime, split, config, out, prefix, center, draws):
    width = min(runtime.contract['max_loras'], runtime.contract['discovery_width'])
    records, expected = {}, [(0, q) for q in range(len(split['support']))]
    for item in draws:
        path = out / 'records' / f'{prefix}_{item["id"]:04d}.json'
        terms = center + ((item['seed'], item['sigma']),)
        records[item['id']] = (path, terms)
    pending = [(cid, path, terms) for cid, (path, terms) in records.items() if not path.is_file()]
    for start in range(0, len(pending), width):
        batch = pending[start:start + width]
        requests = [(cid, q, terms) for cid, _, terms in batch for _, q in expected]
        tick = time.perf_counter()
        rows = runtime.generate_mixed('support', requests)
        seconds = (time.perf_counter() - tick) / len(batch)
        for cid, path, terms in batch:
            result = [row | {'member': 0} for row in rows if row['member'] == cid]
            validate_rows(result, expected, config.max_tokens)
            atomic_json(path, {'record': path.stem, 'panel': 'support', 'terms': [list(t) for t in terms],
                               'rows': result, 'allocated_gpu_s': seconds})
        atomic_json(out / f'{prefix}_progress.json', {'records': start + len(batch) + len(records) - len(pending),
                                                      'total': len(records)})
        print(f'{prefix}: {start + len(batch) + len(records) - len(pending)}/{len(records)}', flush=True)
    output = []
    for path, terms in records.values():
        record = read_json(path)
        if terms_of(record) != terms or record['panel'] != 'support':
            raise ValueError(f'Candidate receipt mismatch {path}')
        validate_rows(record['rows'], expected, config.max_tokens)
        output.append(record)
    return output


def refs(archive, split_path, split):
    baseline, zero_hits, sha = baseline_results(archive, split_path, split)
    redraw_path = archive / 'base_redraw_novel_rescue.json'
    redraw = next(row for row in read_json(redraw_path)['results'] if row['reference_sha256'] == sha)
    if any(cell['base_zero_hit_questions'] != len(zero_hits) for cell in redraw['prefix'].values()):
        raise ValueError('Base redraw uses another zero-hit subset')
    return baseline, zero_hits, sha, redraw


def serve(runtime, split, out, pool, name, size, baseline, zero_hits, redraw):
    support = np.asarray([row['correct'] for row in pool], dtype=bool)
    roster = [pool[i] for i in sorted(tandem_order(support, size).tolist())]
    greedy = _expert_arm(name, roster, 'uniform')
    measurement = {}
    for label, arm in (('greedy', greedy), ('warm', sampled_arm(greedy, .3))):
        path = out / 'serving' / f'{arm.name}.json'
        if not path.is_file():
            result = evaluate(SampledCommitteeRuntime(runtime, pool), 'test', arm, ingress=16, stream=78, audit=True)
            atomic_json(path, result)
        result = read_json(path)
        audit = result['vote_identity']
        keys = [(r['q'], r['member']) for r in result['decoded_rows'] + audit['audit_rows']]
        expected = {(q, slot) for q in range(len(split['test'])) for slot in range(size)}
        if not audit['checked'] or audit['flips'] or len(keys) != len(expected) or set(keys) != expected:
            raise ValueError(f'Incomplete exact ballot audit at {path}')
        if (result['voter_ids'], result['temperature']) != (list(arm.voter_ids), arm.temperature):
            raise ValueError(f'Serving receipt does not match frozen roster: {path}')
        rows = result['questions']
        rescue = novel(rows, zero_hits)
        method_wins = [row['correct'] for row in rows]
        redraw_wins = set(redraw['prefix']['50']['winner_novel_rescue_qids'])
        zero_order = sorted(zero_hits)
        measurement[label] = {key: result[key] for key in ('accuracy_pct','mean_calls','allocated_one_gpu_s','generated_tokens')} | {
            'winner_correct': method_wins, 'coverage_pct': 100 * np.mean([r['full_answer_coverage'] for r in rows]),
            'aggregation_loss_pp': 100 * np.mean([r['full_answer_coverage'] and not r['correct'] for r in rows]),
            'vs_archived_base_k50': paired(method_wins, [r['correct'] for r in baseline]),
            'zero_flips': audit['flips'], 'novel_rescue': rescue,
            'novel_vs_base_redraw_k50': paired([method_wins[q] for q in zero_order],
                                               [q in redraw_wins for q in zero_order]),
            'receipt_sha256': digest(path)}
    measurement['warm_minus_greedy'] = paired(measurement['warm']['winner_correct'], measurement['greedy']['winner_correct'])
    return measurement


def run(args):
    src, out = args.source, args.out.resolve()
    split_path = src / 'split.json'
    split, original = read_json(split_path), read_json(src / 'contract.json')
    counts = scheduled_waves(args.wave1, args.wave2, args.wave3)
    config = TrialConfig(args.seed, args.wave1, args.wave2, original['max_tokens'])
    validate(split, config)
    if original['rank'] != 8 or original['task'] != 'countdown':
        raise ValueError('Expected frozen Qwen rank-8 Countdown contract')
    checkout, model = Path(original['official_checkout']), Path(original['model'])
    if (digest(model/'config.json') != original['model_config_sha256']
            or digest(checkout/'data_handlers/countdown.py') != original['handler_sha256']):
        raise ValueError('BKS model or judge differs from its formal contract')
    baseline, zero_hits, sha, redraw = refs(args.archive, split_path, split)
    contract = original | {'seed': args.seed, 'max_lora_rank': 32 if len(counts) == 3 else 16, 'adapter_dir': str(out/'adapters')}
    manifest = {'source_contract_sha256': digest(src/'contract.json'), 'split_sha256': digest(split_path),
                'base_k50_sha256': sha, 'redraw_sha256': digest(args.archive/'base_redraw_novel_rescue.json'),
                'wave_sizes': list(counts), 'seed': args.seed, 'temperature': [0, .3], 'committee_sizes': [10, 20],
                'dev_gate': 'strict positive paired accuracy gain', 'third_wave_trigger': 'adaptive wave-2 dev gate accepts',
                'code_sha256': {name: digest(HERE / name) for name in ('bks_multibranch_migration.py',
                    'lowrank_center_migration.py', 'phase3_two_wave.py', 'formal_lora_runtime.py', 'formal_serving.py')}}
    if args.branch == 'adaptive':
        write_or_verify(out/'contract.json', manifest)
    if wait_json(out/'contract.json') != manifest:
        raise ValueError('Two cards disagree on the frozen experiment')
    runtime = MigrationRuntime(contract, split)
    branch = args.branch
    static = branch == 'static'
    draws = candidates(sum(counts), args.seed)
    first, second, third = draws[:counts[0]], draws[counts[0]:sum(counts[:2])], draws[sum(counts[:2]):]
    shared = out/'shared.json'
    if not static:
        first_rows = scout(runtime, split, config, out, 'shared_w1', (), first)
        incumbent = measured(runtime, split, config, out, 'shared_base_dev', 'dev', ())
        write_or_verify(shared, {'first': first_rows, 'incumbent': incumbent})
    shared_records = wait_json(shared)
    first_rows, base_dev = shared_records['first'], shared_records['incumbent']
    incumbent = base_dev
    records, gates = list(first_rows), []
    own = []
    for wave, wave_draws in ((1, first), (2, second), (3, third)):
        if not wave_draws:
            break
        if wave == 3 and not wait_json(out/'adaptive_wave3_trigger.json')['run']:
            break
        center = () if static else terms_of(incumbent)
        if wave == 1:
            round_rows = first_rows
        else:
            round_rows = scout(runtime, split, config, out, f'{branch}_w{wave}', center, wave_draws)
            records.extend(round_rows)
            own.extend(round_rows)
        winner = ranked_pool(wave_draws, round_rows)[0]
        dev = measured(runtime, split, config, out, f'{branch}_gate_w{wave}', 'dev', terms_of(winner))
        own.append(dev)
        incumbent, decision = gate(incumbent, dev, config)
        gates.append(decision | {'scout_center_terms': [list(t) for t in center]})
        if wave == 2 and not static:
            write_or_verify(out/'adaptive_wave3_trigger.json', {'run': bool(third and decision['accepted'])})
        if wave >= 2:
            pool = ranked_pool(draws[:len(records)], records)
            write_or_verify(out/'pools'/f'{branch}_w{wave}.json', {'candidates': pool,
                'offline': ledger([*first_rows, base_dev, *own], config.max_tokens), 'gates': gates,
                'terminal_terms': incumbent['terms']})
    for name in BRANCHES:
        wait_json(out/'pools'/f'{name}_w2.json')
        if third and wait_json(out/'adaptive_wave3_trigger.json')['run']:
            wait_json(out/'pools'/f'{name}_w3.json')
    result = {}
    for wave in (2, 3):
        path = out/'pools'/f'{branch}_w{wave}.json'
        if not path.is_file():
            continue
        saved = read_json(path)
        other_branch = 'adaptive' if static else 'static'
        other = read_json(out/'pools'/f'{other_branch}_w{wave}.json')
        if (saved['offline']['pairs'],saved['offline']['generated_token_ceiling']) != (
                other['offline']['pairs'],other['offline']['generated_token_ceiling']):
            raise ValueError('Unequal offline budget across paired branches')
        result[str(wave)] = {'offline': saved['offline'], 'gates': saved['gates'], 'serving': {
            str(k): serve(runtime, split, out, saved['candidates'], f'{branch}_w{wave}_k{k}', k, baseline, zero_hits, redraw)
            for k in (10, 20)}}
    write_or_verify(out/f'{branch}_summary.json', {'status': 'COMPLETE', 'waves': result, 'base_integrity': runtime.verify_base()})
    if not static:
        summaries = {name: wait_json(out/f'{name}_summary.json') for name in BRANCHES}
        comparisons = {}
        for wave, value in summaries['adaptive']['waves'].items():
            comparisons[wave] = {}
            for k, arms in value['serving'].items():
                comparisons[wave][k] = {}
                for temp in ('greedy','warm'):
                    a = arms[temp]['winner_correct']
                    b = summaries['static']['waves'][wave]['serving'][k][temp]['winner_correct']
                    comparisons[wave][k][temp] = {'accuracy': paired(a,b),
                        'zero_hit_subset': paired([a[q] for q in sorted(zero_hits)], [b[q] for q in sorted(zero_hits)])}
        atomic_json(out/'summary.json', {'status':'COMPLETE', 'branches': summaries,
                    'adaptive_minus_static': comparisons, 'base_redraw': redraw, 'contract_sha256': digest(out/'contract.json')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'archive', 'out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--branch', choices=BRANCHES, required=True)
    parser.add_argument('--seed', type=int, default=7351)
    parser.add_argument('--wave1', type=int, default=32)
    parser.add_argument('--wave2', type=int, default=32)
    parser.add_argument('--wave3', type=int, default=16)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / f'{args.branch}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == '__main__':
    main()
