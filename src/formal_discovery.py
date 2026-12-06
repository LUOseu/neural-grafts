#!/usr/bin/env python3
"""Checkpointed, multi-GPU Countdown discovery on a shared filesystem."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import tempfile
import time


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix='.checkpoint-', delete=False) as handle:
        json.dump(value, handle, allow_nan=False, separators=(',', ':'))
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(handle.name, path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prompt_signature(messages):
    return tuple((entry['role'], ' '.join(entry['content'].split())) for entry in messages)


def mistral_head_override(config):
    # Transformers exposes None for older Mistral configs; vLLM treats the field as numeric.
    if config.get('model_type') != 'mistral' or config.get('head_dim') is not None:
        return {}
    hidden, heads = config.get('hidden_size'), config.get('num_attention_heads')
    if (type(hidden) is not int or type(heads) is not int or not 0 < heads <= hidden
            or hidden % heads):
        raise ValueError('Cannot infer Mistral head_dim from its hidden size and attention heads')
    return {'head_dim': hidden // heads}


class Runtime:
    def __init__(self, contract, split):
        os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0')
        sys.path.insert(0, contract['official_checkout'])
        from vllm import LLM, SamplingParams

        self.contract = contract
        self.task = contract.get('task', 'countdown')
        self.sampling = SamplingParams
        if self.task == 'gsm8k':
            from data_handlers.gsm8k import GSM8KHandler

            self.handler = GSM8KHandler()
        else:
            from data_handlers.countdown import CountdownHandler, SYSTEM_MESSAGE, USER_TEMPLATE

            self.handler = CountdownHandler()
            self.countdown_prompt = SYSTEM_MESSAGE, USER_TEMPLATE
        started = time.perf_counter()
        model_config = read_json(Path(contract['model']) / 'config.json')
        override = mistral_head_override(model_config)
        self.engine = LLM(
            model=contract['model'], dtype='bfloat16', tensor_parallel_size=1,
            worker_extension_cls='utils.worker_extn.WorkerExtension',
            enforce_eager=contract['eager'], enable_prefix_caching=False,
            gpu_memory_utilization=contract['gpu_util'], max_model_len=2048,
            max_num_seqs=contract['max_num_seqs'],
            max_num_batched_tokens=contract['max_num_batched_tokens'], disable_log_stats=True,
            **({'hf_overrides': override} if override else {}),
        )
        tokenizer = self.engine.get_tokenizer()
        self.split = split
        self.prompts = {
            name: [tokenizer.apply_chat_template(self.messages(row), tokenize=False, add_generation_prompt=True)
                   for row in split[name]]
            for name in ('support', 'dev', 'test')
        }
        # A fixed synthetic warm-up keeps a test-only run independent of the support panel.
        warmup = (self.prompts['support'][0] if self.prompts['support'] else
                  tokenizer.apply_chat_template([{'role': 'user', 'content': 'Reply with OK.'}],
                                                tokenize=False, add_generation_prompt=True))
        self.engine.generate([warmup], self.sampling(temperature=0, max_tokens=8), use_tqdm=False)
        self.snapshot = self.rpc('ts_snapshot_base', 'gpu')
        self.setup_s = time.perf_counter() - started

    def rpc(self, method, *params):
        return self.engine.collective_rpc(method, args=params)[0]

    def messages(self, item):
        if self.task == 'gsm8k':
            return item['messages']
        system, user = self.countdown_prompt
        return [{'role': 'system', 'content': system},
                {'role': 'user', 'content': user.format(numbers=item['numbers'], target=item['target'])}]

    def score(self, text, item):
        if self.task == 'gsm8k':
            truth = item['ground_truth']
            answer = self.handler.extract_answer_for_voting(text) or ''
            correct = bool(answer and self.handler.compute_reward(self.handler.format_answer_for_check(answer), truth) > 0)
            return answer, correct, float(self.handler.compute_reward(text, truth))
        answer, valid, _ = self.handler.extract_answer_for_voting(text, item['numbers'])
        answer = answer if valid else ''
        return answer, bool(answer and self.handler.is_voted_answer_correct(answer, item)), float(self.handler.compute_reward(text, item))

    def generate(self, split_name, assignments, temperature=0.0, perturbation=None, stream=0,
                 max_tokens=None):
        """Run one weight configuration with deterministic per-ballot RNG."""
        if not assignments:
            return []
        prompts = [self.prompts[split_name][q] for _, q in assignments]
        settings = [self.sampling(
            temperature=temperature, top_p=.95 if temperature else 1.0,
            seed=(self.contract['seed'] + stream * 10**7 + slot * 10**4 + q) % (2**31),
            max_tokens=self.contract['max_tokens'] if max_tokens is None else max_tokens,
        ) for slot, q in assignments]
        if perturbation is not None:
            self.rpc('perturb_self_weights', int(perturbation[0]), float(perturbation[1]), False)
        try:
            outputs = self.engine.generate(prompts, settings, use_tqdm=False)
        finally:
            if perturbation is not None:
                restored = self.rpc('ts_restore_base')
                if restored['restored'] != self.snapshot['n_tensors']:
                    raise RuntimeError('Snapshot restoration did not cover the whole base')
        if len(outputs) != len(assignments):
            raise RuntimeError('Generation returned an incomplete ballot batch')
        rows = []
        for (slot, q), output in zip(assignments, outputs):
            pred = output.outputs[0]
            item = self.split[split_name][q]
            answer, correct, reward = self.score(pred.text, item)
            row = {'q': q, 'member': slot, 'answer': answer, 'correct': correct, 'reward': reward,
                   'tokens': len(pred.token_ids), 'prompt_tokens': len(output.prompt_token_ids)}
            if self.contract.get('retain_raw_ballots', False):
                row.update(text=pred.text, token_ids=list(pred.token_ids), finish_reason=pred.finish_reason)
            rows.append(row)
        return rows


def candidates(n, seed):
    rng = random.Random(seed)
    seeds = rng.sample(range(2**31), n)
    return [{'id': i, 'seed': s, 'sigma': rng.choice((.0005, .001, .002))} for i, s in enumerate(seeds)]


def check_split(split, support_size, task='countdown'):
    if len(split['support']) != support_size or len(split['dev']) < 40 or len(split['test']) < 200:
        raise ValueError('Expected exact support size, at least 40 dev and 200 held-out questions')
    all_items = [r for key in ('support', 'dev', 'test') for r in split[key]]
    if task == 'gsm8k':
        keys = [prompt_signature(x['messages']) for x in all_items]
    else:
        keys = [(tuple(sorted(x['numbers'])), x['target']) for x in all_items]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate questions within or across splits')


def prepare(args):
    directory = args.run_dir.resolve()
    plan = read_json(args.split)
    sizes, keep = args.sizes, args.keep
    if not 0 < sizes[0] < sizes[1] < sizes[2] or not 10 <= keep[1] <= keep[0] <= args.population:
        raise ValueError('Invalid screening plan')
    check_split(plan, sizes[-1], args.task)
    pair_budget = args.population * sizes[0] + keep[0] * (sizes[1] - sizes[0]) + keep[1] * (sizes[2] - sizes[1])
    model = Path(args.model).resolve()
    checkout = Path(args.official_checkout).resolve()
    record = {
        'seed': args.seed, 'task': args.task, 'population': args.population, 'sizes': sizes, 'keep': keep,
        'primary_pair_budget': pair_budget, 'random_pool_size': pair_budget // sizes[-1],
        'model': str(model), 'official_checkout': str(checkout),
        'model_config_sha256': digest(model / 'config.json'),
        'worker_sha256': digest(checkout / 'utils/worker_extn.py'),
        'handler_sha256': digest(checkout / 'data_handlers' / f'{args.task}.py'),
        'runner_sha256': digest(__file__), 'split_sha256': digest(args.split),
        'gpu_util': args.gpu_util, 'max_num_seqs': args.max_num_seqs,
        'max_num_batched_tokens': args.max_num_batched_tokens, 'max_tokens': args.max_tokens,
        'eager': not args.cuda_graphs,
    }
    if args.task == 'gsm8k':
        record['reward_sha256'] = digest(checkout / 'utils/reward_score/gsm8k.py')
    directory.mkdir(parents=True, exist_ok=True)
    contract_path = directory / 'contract.json'
    if contract_path.exists():
        if read_json(contract_path) != record or read_json(directory / 'split.json') != plan:
            raise ValueError('Resume must use the original scientific and runtime contract')
    else:
        atomic_json(directory / 'split.json', plan)
        atomic_json(contract_path, record)
    return record


def load_records(directory, phase, ids, q_start, q_end):
    root = directory / 'ballots' / phase
    records = {}
    for cid in ids:
        path = root / f'{cid:06d}.json'
        if path.exists():
            record = read_json(path)
            if record['id'] != cid or [r['q'] for r in record['rows']] != list(range(q_start, q_end)):
                raise ValueError(f'Bad candidate checkpoint {path}')
            records[cid] = record
    return records


def shard(args):
    import fcntl

    directory = args.run_dir.resolve()
    contract, split = (read_json(directory / name) for name in ('contract.json', 'split.json'))
    while True:
        used = subprocess.check_output(['nvidia-smi', '-i', str(args.gpu), '--query-gpu=memory.used',
                                        '--format=csv,noheader,nounits'], text=True).strip()
        if int(used) < 500:
            break
        print(f'GPU {args.gpu} occupied ({used} MiB); waiting to join', flush=True)
        time.sleep(30)
    runtime = Runtime(contract, split)
    invocation = args.invocation
    atomic_json(directory / 'runtime' / f'{invocation}_{args.slot}.json',
                {'setup_s': runtime.setup_s, 'snapshot': runtime.snapshot, 'gpu': args.gpu})
    if args.probe:
        runs = []
        for count in (8, 16, 32, 72):
            start = time.perf_counter()
            rows = runtime.generate('support', [(0, q) for q in range(min(count, len(split['support'])))],
                                    perturbation=(23191, .001), max_tokens=128)
            seconds = time.perf_counter() - start
            tokens = sum(r['tokens'] for r in rows)
            memory = subprocess.check_output(['nvidia-smi', '-i', str(args.gpu), '--query-gpu=memory.used',
                                              '--format=csv,noheader,nounits'], text=True).strip()
            runs.append({'batch': len(rows), 'seconds': seconds, 'tokens': tokens,
                         'tokens_per_s': tokens / seconds, 'memory_used_mib': int(memory)})
        atomic_json(directory / 'batch_probe.json', {'token_cap': 128, 'runs': runs})

    for phase in ('s1', 's2', 's3', 'random'):
        plan_file = directory / 'plans' / f'{phase}.json'
        while not plan_file.exists():
            time.sleep(1)
        plan = read_json(plan_file)
        q_start, q_end = plan['q_range']
        items = plan['candidates']
        ordered = [candidate for offset in range(args.shards)
                   for candidate in items[(args.slot + offset) % args.shards::args.shards]]
        ballot_dir = directory / 'ballots' / phase
        lock_dir = directory / 'claims' / phase
        lock_dir.mkdir(parents=True, exist_ok=True)
        for candidate in ordered:
            cid = candidate['id']
            target = ballot_dir / f'{cid:06d}.json'
            if target.exists():
                continue
            with (lock_dir / f'{cid:06d}.lock').open('a') as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if target.exists():
                    continue
                start = time.time()
                rows = runtime.generate('support', [(cid, q) for q in range(q_start, q_end)],
                                        perturbation=(candidate['seed'], candidate['sigma']))
                end = time.time()
                record = candidate | {'rows': rows, 'start_unix_s': start, 'end_unix_s': end,
                                      'allocated_gpu_s': end - start, 'gpu': args.gpu,
                                      'invocation': invocation}
                atomic_json(target, record)
                print(f'{phase} candidate {cid} / {len(rows)}q / {end-start:.2f}s', flush=True)


def rank(roster, collected):
    return sorted(roster, key=lambda c: (-sum(round(r['reward'] * 100) for r in collected[c['id']]), c['id']))


def arm_summary(phases, ranked, collected):
    measurements = [record for phase in phases for record in phase]
    stage_rows = [r for record in measurements for r in record['rows']]
    return {
        'candidates': [c | {'correct': [r['correct'] for r in collected[c['id']]],
                            'reward': [r['reward'] for r in collected[c['id']]],
                            'reward_mean': sum(r['reward'] for r in collected[c['id']]) / len(collected[c['id']]),
                            'tokens': sum(r['tokens'] for r in collected[c['id']])} for c in ranked],
        'candidate_question_pairs': len(stage_rows), 'generated_tokens': sum(r['tokens'] for r in stage_rows),
        'prompt_tokens': sum(r['prompt_tokens'] for r in stage_rows),
        'allocated_gpu_s': sum(r['allocated_gpu_s'] for r in measurements),
        'gpu_s_definition': 'sum of candidate-batch occupied seconds; engine setup and arm-level pauses separate',
        'wall_s': sum(max(r['end_unix_s'] for r in phase) - min(r['start_unix_s'] for r in phase) for phase in phases),
    }


def run(args):
    import fcntl

    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'coordinator.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_locked(args, directory)


def run_locked(args, directory):
    contract = prepare(args)
    if (directory / 'discovery.json').exists():
        print('Discovery already complete', flush=True)
        return
    if not args.mock and (len(args.gpus) != 4 or len(set(args.gpus)) != 4):
        raise ValueError('Formal discovery requires four distinct GPU indices')
    invocation = str(time.time_ns())
    processes, logs = [], []

    def phase(key, roster, start, stop):
        path = directory / 'plans' / f'{key}.json'
        plan = {'q_range': [start, stop], 'candidates': roster}
        if path.exists() and read_json(path) != plan:
            raise ValueError(f'Inconsistent resumed stage {key}')
        atomic_json(path, plan)
        ids = [c['id'] for c in roster]
        if args.mock:
            for candidate in roster:
                cid = candidate['id']
                dest = directory / 'ballots' / key / f'{cid:06d}.json'
                if not dest.exists():
                    rows = [{'q': q, 'tokens': 4, 'prompt_tokens': 7, 'reward': float((cid + q) % 3 == 0),
                             'correct': (cid + q) % 3 == 0} for q in range(start, stop)]
                    atomic_json(dest, candidate | {'rows': rows, 'start_unix_s': 1, 'end_unix_s': 2,
                                                   'allocated_gpu_s': 1, 'gpu': cid % 4})
        previous = None
        while True:
            progress = load_records(directory, key, ids, start, stop)
            if len(progress) != previous:
                atomic_json(directory / 'progress.json', {'phase': key, 'done': len(progress), 'total': len(ids)})
                previous = len(progress)
            if len(progress) == len(ids):
                return list(progress.values())
            for process in processes:
                if process.poll() not in (None, 0):
                    raise RuntimeError(f'Shard {process.pid} exited during {key}, status {process.returncode}')
            if processes and all(process.poll() is not None for process in processes):
                raise RuntimeError(f'All shards exited before {key} was complete')
            time.sleep(2)

    try:
        if not args.mock:
            for slot, gpu in enumerate(args.gpus):
                command = [sys.executable, '-u', __file__, 'shard', '--run-dir', str(directory),
                           '--slot', str(slot), '--shards', str(len(args.gpus)), '--gpu', str(gpu),
                           '--invocation', invocation]
                if args.batch_probe and slot == 0 and not (directory / 'batch_probe.json').exists():
                    command.append('--probe')
                log = (directory / f'shard-{slot}.log').open('a', buffering=1)
                logs.append(log)
                processes.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                                   env=os.environ | {'CUDA_VISIBLE_DEVICES': str(gpu)},
                                                   start_new_session=True))
        roster = candidates(args.population, args.seed)
        collected = {c['id']: [] for c in roster}
        phases = []
        start = 0
        for i, stop in enumerate(args.sizes):
            measured = phase(f's{i+1}', roster, start, stop)
            phases.append(measured)
            for record in measured:
                collected[record['id']].extend(record['rows'])
            roster = rank(roster, collected)
            if i < len(args.keep):
                roster = roster[:args.keep[i]]
            start = stop
        primary = arm_summary(phases, roster, collected)
        atomic_json(directory / 'primary.json', primary)
        random_roster = candidates(contract['random_pool_size'], args.seed + 100_003)
        random_stage = phase('random', random_roster, 0, args.sizes[-1])
        random_rows = {row['id']: row['rows'] for row in random_stage}
        random_result = arm_summary([random_stage], rank(random_roster, random_rows), random_rows)
        assert primary['candidate_question_pairs'] == contract['primary_pair_budget']
        assert 0 <= primary['candidate_question_pairs'] - random_result['candidate_question_pairs'] < args.sizes[-1]
        atomic_json(directory / 'discovery.json', {'primary': primary, 'random_pool': random_result})
        atomic_json(directory / 'progress.json', {'phase': 'discovery_complete'})
        print('FORMAL_DISCOVERY_DONE', flush=True)
    finally:
        for process in processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
        for process in processes:
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        for log in logs:
            log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='mode', required=True)
    master = subs.add_parser('run')
    master.add_argument('--run-dir', required=True, type=Path)
    master.add_argument('--split', required=True, type=Path)
    master.add_argument('--model', required=True)
    master.add_argument('--official-checkout', required=True)
    master.add_argument('--task', choices=('countdown', 'gsm8k'), default='countdown')
    master.add_argument('--gpus', nargs='+', type=int, default=[0, 1, 2, 3])
    master.add_argument('--population', type=int, default=256)
    master.add_argument('--sizes', nargs=3, type=int, default=[16, 48, 120])
    master.add_argument('--keep', nargs=2, type=int, default=[128, 48])
    master.add_argument('--seed', type=int, default=2861)
    master.add_argument('--gpu-util', type=float, default=.58)
    master.add_argument('--max-num-seqs', type=int, default=96)
    master.add_argument('--max-num-batched-tokens', type=int, default=8192)
    master.add_argument('--max-tokens', type=int, default=1024)
    master.add_argument('--cuda-graphs', action='store_true')
    master.add_argument('--batch-probe', action='store_true')
    master.add_argument('--mock', action='store_true')
    worker = subs.add_parser('shard')
    worker.add_argument('--run-dir', required=True, type=Path)
    worker.add_argument('--slot', required=True, type=int)
    worker.add_argument('--shards', required=True, type=int)
    worker.add_argument('--gpu', required=True, type=int)
    worker.add_argument('--invocation', required=True)
    worker.add_argument('--probe', action='store_true')
    args = parser.parse_args()
    def handle_signal(signum, _):
        raise KeyboardInterrupt(f'Interrupted by signal {signum}; completed candidates stay on disk')
    signal.signal(signal.SIGTERM, handle_signal)
    (run if args.mode == 'run' else shard)(args)


if __name__ == '__main__':
    main()
