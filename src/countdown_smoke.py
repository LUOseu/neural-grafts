#!/usr/bin/env python3
"""One-GPU Countdown smoke with live, exact-certified voting in both arms."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time


def signature(row):
    return tuple(sorted(row['numbers'])), row['target']


def make_splits(support_file, test_file, support_size, dev_size, test_size, seed, test_start=0):
    support = json.loads(support_file.read_text())
    test = json.loads(test_file.read_text())
    test_signatures = {signature(row) for row in test}
    training = {signature(row): row for row in support if signature(row) not in test_signatures}
    items = list(training.values())
    random.Random(seed).shuffle(items)
    if (len(items) < support_size + dev_size or len(test) < test_start + test_size
            or len(test_signatures) != len(test)):
        raise ValueError('Insufficient unique, disjoint Countdown questions')
    return items[:support_size], items[support_size:support_size + dev_size], test[test_start:test_start + test_size]


def winner(votes):
    valid = Counter(vote for vote in votes if vote)
    return valid.most_common(1)[0][0] if valid else ''


def certified(votes, remaining):
    valid = Counter(vote for vote in votes if vote).most_common(2)
    if not valid:
        return False
    second = valid[1][1] if len(valid) == 2 else 0
    return valid[0][1] > second + remaining


def evaluate(generate, questions, voter_count, check_full=False):
    started = time.perf_counter()
    started_unix = time.time()
    votes = {q: {} for q in range(len(questions))}
    decoded = []
    latency = {}
    for member in range(voter_count):
        active = [q for q in votes if q not in latency]
        if not active:
            break
        rows = generate(member, active, questions)
        decoded.extend(rows)
        for row in rows:
            q = row['q']
            votes[q][member] = row['answer']
            if member + 1 == voter_count or certified(votes[q].values(), voter_count - member - 1):
                latency[q] = time.perf_counter() - started
    elapsed = time.perf_counter() - started
    stopped_unix = time.time()
    choices = [winner(votes[q].values()) for q in votes]
    identity = {'checked': False}
    if check_full:
        audit_start = time.perf_counter()
        audit_rows = []
        for member in range(voter_count):
            skipped = [q for q in votes if member not in votes[q]]
            if skipped:
                rows = generate(member, skipped, questions)
                audit_rows.extend(rows)
                for row in rows:
                    votes[row['q']][member] = row['answer']
        full = [winner(votes[q][i] for i in range(voter_count)) for q in votes]
        identity = {
            'checked': True, 'skipped_calls_filled': len(audit_rows),
            'flips': sum(a != b for a, b in zip(choices, full)),
            'audit_seconds': time.perf_counter() - audit_start,
            'audit_generated_tokens': sum(row['tokens'] for row in audit_rows),
            'rows': audit_rows,
        }
        if identity['flips']:
            raise AssertionError(f'Certified vote differed from complete ballot: {identity}')
    counts = Counter(row['q'] for row in decoded)
    ordered = sorted(latency.values())
    by_q = [
        {'q': q, 'decision_s': latency[q], 'calls': counts[q], 'answer': choices[q],
         'correct': questions[q]['handler'].is_voted_answer_correct(choices[q], questions[q]['gt'])}
        for q in votes
    ]
    return {
        'accuracy_pct': 100 * sum(row['correct'] for row in by_q) / len(by_q),
        'wall_s': elapsed, 'allocated_one_gpu_s': elapsed,
        'start_unix_s': started_unix, 'end_unix_s': stopped_unix,
        'generated_tokens': sum(row['tokens'] for row in decoded),
        'prompt_tokens': sum(row['prompt_tokens'] for row in decoded),
        'mean_calls': len(decoded) / len(votes),
        'latency_p50_s': ordered[(len(ordered) - 1) // 2],
        'latency_p95_s': ordered[(95 * len(ordered) + 99) // 100 - 1],
        'questions': by_q, 'decoded_rows': decoded, 'vote_identity': identity,
    }


def screen_candidates(decode_candidate, ids, selected, candidates, journal):
    rows = []
    for member in selected:
        started = time.perf_counter()
        outcomes = decode_candidate(member, ids)
        spent = time.perf_counter() - started
        rows.extend(outcomes)
        journal.write(json.dumps({'q_ids': ids, 'candidate': candidates[member],
                                  'member': member, 'wall_s': spent, 'outputs': outcomes}) + '\n')
        journal.flush()
        print(f'Discovery questions {ids[0]}–{ids[-1]} candidate {member}: completed', flush=True)
    return rows


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--official-checkout', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--support', type=Path, required=True)
    parser.add_argument('--test', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reuse-offline', type=Path,
                        help='Existing completed discovery and dev run. Reuse roster and temperature; serve both arms afresh.')
    parser.add_argument('--population', type=int, default=12)
    parser.add_argument('--first-size', type=int, default=8)
    parser.add_argument('--last-size', type=int, default=16)
    parser.add_argument('--dev-size', type=int, default=12)
    parser.add_argument('--test-size', type=int, default=12)
    parser.add_argument('--test-start', type=int, default=0)
    parser.add_argument('--k', type=int, default=8)
    parser.add_argument('--keep', type=int, default=8)
    parser.add_argument('--seed', type=int, default=2718)
    parser.add_argument('--max-tokens', type=int, default=1024)
    parser.add_argument('--gpu-util', type=float, default=.50)
    args = parser.parse_args()
    if (not 0 < args.k <= args.keep < args.population or not 0 < args.first_size < args.last_size
            or not 0 < args.dev_size or not 0 < args.test_size or args.test_start < 0):
        parser.error('Need 0 < k <= keep < population and positive disjoint split sizes')
    return args


def main():
    args = parse_args()
    splits = make_splits(args.support, args.test, args.last_size, args.dev_size,
                         args.test_size, args.seed, args.test_start)
    os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0')
    sys.path.insert(0, str(args.official_checkout.resolve()))
    import numpy as np
    from vllm import LLM, SamplingParams
    from data_handlers.countdown import CountdownHandler, SYSTEM_MESSAGE, USER_TEMPLATE

    args.out.mkdir(parents=True, exist_ok=False)
    manifest = {key: str(val) if isinstance(val, Path) else val for key, val in vars(args).items()}
    manifest['support_sha256'] = hashlib.sha256(args.support.read_bytes()).hexdigest()
    manifest['test_sha256'] = hashlib.sha256(args.test.read_bytes()).hexdigest()
    manifest['worker_sha256'] = hashlib.sha256(
        (args.official_checkout / 'utils/worker_extn.py').read_bytes()).hexdigest()
    manifest['gpus'] = subprocess.check_output([
        'nvidia-smi', '--query-gpu=index,name,uuid,memory.used,memory.total', '--format=csv,noheader',
    ], text=True).strip()
    manifest['CUDA_VISIBLE_DEVICES'] = os.environ.get('CUDA_VISIBLE_DEVICES')
    if args.reuse_offline is not None:
        original = json.loads((args.reuse_offline / 'manifest.json').read_text())
        may_change = {'out', 'reuse_offline', 'gpus', 'CUDA_VISIBLE_DEVICES'}
        for key, value in manifest.items():
            if key not in may_change and original.get(key) != value:
                raise ValueError(f'Offline probe mismatch for {key}: {original.get(key)!r} vs {value!r}')
        completed = json.loads((args.reuse_offline / 'offline.json').read_text())
    else:
        completed = None
    (args.out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (args.out / 'split.json').write_text(json.dumps(dict(zip(('support', 'dev', 'test'), splits)), indent=2) + '\n')

    print('Loading checkpoint and allocating one GPU', flush=True)
    t0 = time.perf_counter()
    engine = LLM(model=str(args.model), dtype='bfloat16', tensor_parallel_size=1,
                 worker_extension_cls='utils.worker_extn.WorkerExtension', enforce_eager=True,
                 gpu_memory_utilization=args.gpu_util, max_model_len=2048, enable_prefix_caching=False,
                 disable_log_stats=True)
    startup = time.perf_counter() - t0
    tokenizer = engine.get_tokenizer()
    handler = CountdownHandler()

    def encode(items):
        return [dict(handler=handler, gt=item, prompt=tokenizer.apply_chat_template([
            {'role': 'system', 'content': SYSTEM_MESSAGE},
            {'role': 'user', 'content': USER_TEMPLATE.format(numbers=item['numbers'], target=item['target'])},
        ], tokenize=False, add_generation_prompt=True)) for item in items]

    support, dev, test = map(encode, splits)
    rng = np.random.default_rng(args.seed)
    seeds = rng.choice(2 ** 31, size=args.population, replace=False)
    sigmas = rng.choice([0.0005, 0.001, 0.002], size=args.population)
    candidates = [(int(seed), float(sigma)) for seed, sigma in zip(seeds, sigmas)]

    def rpc(method, *params):
        return engine.collective_rpc(method, args=params)[0]

    warmup_started = time.perf_counter()
    engine.generate([support[0]['prompt']], SamplingParams(temperature=0, max_tokens=8), use_tqdm=False)
    warmup = time.perf_counter() - warmup_started
    t0 = time.perf_counter()
    snapshot = rpc('ts_snapshot_base', 'gpu')
    snapshot_s = time.perf_counter() - t0

    def decode(member, indices, questions, temperature, perturbation=None, stream=0):
        samples = [SamplingParams(
            temperature=temperature, top_p=0.95 if temperature else 1.0,
            seed=args.seed + stream * 10**7 + member * 10**4 + q, max_tokens=args.max_tokens,
        ) for q in indices]
        if perturbation is not None:
            rpc('perturb_self_weights', *perturbation, False)
        try:
            outs = engine.generate([questions[q]['prompt'] for q in indices], samples, use_tqdm=False)
        finally:
            if perturbation is not None:
                restored = rpc('ts_restore_base')
                if restored['restored'] != snapshot['n_tensors']:
                    raise RuntimeError('Exact restoration did not cover every snapshotted tensor')
        if len(outs) != len(indices):
            raise RuntimeError('Generator returned a different number of requests than submitted')
        rows = []
        for q, output in zip(indices, outs):
            pred = output.outputs[0]
            gt = questions[q]['gt']
            result, valid, _ = handler.extract_answer_for_voting(pred.text, gt['numbers'])
            rows.append({'q': q, 'member': member, 'answer': result if valid else '',
                         'reward': handler.compute_reward(pred.text, gt), 'tokens': len(pred.token_ids),
                         'prompt_tokens': len(output.prompt_token_ids)})
        return rows

    def decode_candidate(member, ids):
        return decode(member, ids, support, 0.0, candidates[member])

    def ranking(rows):
        totals = Counter()
        for row in rows:
            totals[row['member']] += round(100 * row['reward'])
        return sorted(totals, key=lambda member: (-totals[member], member))

    if completed is None:
        t0 = time.perf_counter()
        calibration_started = time.time()
        calibration = {}
        for temp in (0.3, 0.6, 1.0):
            calibration[temp] = evaluate(
                lambda member, ids, questions: decode(member, ids, questions, temp, stream=1), dev, args.k
            )
            (args.out / f'dev_T{temp:.1f}.json').write_text(json.dumps(calibration[temp], indent=2) + '\n')
            print(f'Dev base T={temp}: {calibration[temp]["accuracy_pct"]:.2f}%', flush=True)
        temperature = min(calibration, key=lambda t: (-calibration[t]['accuracy_pct'],
                                                      calibration[t]['generated_tokens'], t))
        calibration_s = time.perf_counter() - t0
        calibration_stopped = time.time()

        t0 = time.perf_counter()
        discovery_started = time.time()
        with (args.out / 'discovery_progress.jsonl').open('w') as journal:
            early = screen_candidates(decode_candidate, list(range(args.first_size)),
                                      list(range(args.population)), candidates, journal)
            first_stage_seconds = time.perf_counter() - t0
            survivors = ranking(early)[:args.keep]
            last = screen_candidates(decode_candidate, list(range(args.first_size, args.last_size)),
                                      survivors, candidates, journal)
        roster = ranking([row for row in early if row['member'] in survivors] + last)[:args.k]
        discovery_s = time.perf_counter() - t0
        discovery_stopped = time.time()
        discovery = {
            'wall_s': discovery_s, 'allocated_one_gpu_s': discovery_s,
            'start_unix_s': discovery_started, 'end_unix_s': discovery_stopped,
            'first_stage_s': first_stage_seconds, 'second_stage_and_rank_s': discovery_s - first_stage_seconds,
            'candidate_question_pairs': len(early) + len(last),
            'generated_tokens': sum(row['tokens'] for row in early + last),
            'prompt_tokens': sum(row['prompt_tokens'] for row in early + last),
            'survivors': survivors, 'roster': roster, 'population': candidates, 'rows': early + last,
        }
        completed = {
            'startup_s': startup, 'warmup_s': warmup, 'snapshot_s': snapshot_s, 'snapshot': snapshot,
            'base_calibration_s': calibration_s, 'base_temperature': temperature,
            'base_calibration_start_unix_s': calibration_started, 'base_calibration_end_unix_s': calibration_stopped,
            'base_calibration': calibration, 'expert_discovery': discovery,
        }
    else:
        temperature = completed['base_temperature']
        discovery = completed['expert_discovery']
        roster = discovery['roster']
        if [tuple(row) for row in discovery['population']] != candidates or len(roster) != args.k:
            raise ValueError('Offline roster does not correspond to the requested population')
        completed['restarted_serving_setup'] = {'startup_s': startup, 'warmup_s': warmup,
                                                'snapshot_s': snapshot_s, 'snapshot': snapshot}
    (args.out / 'offline.json').write_text(json.dumps(completed, indent=2) + '\n')

    def base(member, ids, questions):
        return decode(member, ids, questions, temperature, stream=2)

    def experts(member, ids, questions):
        return decode(member, ids, questions, 0.0, candidates[roster[member]], stream=2)

    results = {}
    for name, decoder in [('base_tt_mv', base), ('screened_experts', experts)]:
        results[name] = evaluate(decoder, test, args.k, check_full=True)
        (args.out / f'{name}.json').write_text(json.dumps(results[name], indent=2) + '\n')
        print(name, {k: v for k, v in results[name].items() if isinstance(v, (int, float))}, flush=True)
    print('DENSE_7B_SMOKE_DONE', flush=True)


if __name__ == '__main__':
    main()
