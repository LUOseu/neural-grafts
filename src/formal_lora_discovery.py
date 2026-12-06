#!/usr/bin/env python3
"""Reserve-SH discovery with checkpointed multi-adapter batches on two GPUs."""

import argparse
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from formal_discovery import arm_summary, atomic_json, candidates, check_split, digest, load_records, rank, read_json
from formal_lora_runtime import LoRARuntime


def prepare(args):
    directory = args.run_dir.resolve()
    model = Path(args.model).resolve()
    checkout = Path(args.official_checkout).resolve()
    sizes, keep = list(args.sizes), list(args.keep)
    if not 0 < sizes[0] < sizes[1] < sizes[2] or not 40 <= keep[1] <= keep[0] <= args.population:
        raise ValueError('Reserve-SH requires increasing panels and at least 4K survivors for K=10')
    if not 0 < args.layer_fraction <= 1 or not 0 < args.gpu_util < 1:
        raise ValueError('Invalid GPU utilization or layer fraction')
    if not 1 <= args.discovery_width <= args.max_loras or args.max_num_seqs < args.max_loras:
        raise ValueError('Invalid discovery micro-wave width or engine limits')
    data = read_json(args.split)
    check_split(data, sizes[-1])
    pair_budget = args.population * sizes[0] + keep[0] * (sizes[1] - sizes[0]) + keep[1] * (sizes[2] - sizes[1])
    manifest = {
        'backend': 'vllm_multilora_unmerged', 'seed': args.seed, 'task': 'countdown',
        'population': args.population, 'sizes': sizes, 'keep': keep, 'primary_pair_budget': pair_budget,
        'random_pool_size': pair_budget // sizes[-1], 'model': str(model), 'official_checkout': str(checkout),
        'model_config_sha256': digest(model / 'config.json'), 'handler_sha256': digest(checkout / 'data_handlers/countdown.py'),
        'split_sha256': digest(args.split), 'rank': args.rank, 'family': args.family, 'layer_fraction': args.layer_fraction,
        'gpu_util': args.gpu_util, 'max_num_seqs': args.max_num_seqs, 'max_model_len': args.max_model_len,
        'max_loras': args.max_loras, 'max_tokens': args.max_tokens, 'discovery_width': args.discovery_width,
        'max_num_batched_tokens': getattr(args, 'max_num_batched_tokens', 4096),
        'adapter_dir': str(directory / 'adapters'), 'dense_snapshot': False,
        'rms_definition': 'per-target-projection RMS, matched to numeric RandOpt sigma; late-layer subspace',
        'source_sha256': {name: digest(Path(__file__).with_name(name)) for name in (
            'formal_lora_discovery.py', 'formal_lora_runtime.py', 'formal_discovery.py', 'speclr_smoke.py')},
    }
    if manifest['random_pool_size'] < 10:
        raise ValueError('Matched-budget random pool has fewer than ten candidates')
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'contract.json'
    if path.exists():
        if read_json(path) != manifest or read_json(directory / 'split.json') != data:
            raise ValueError('Resume must match the original LoRA discovery contract')
    else:
        atomic_json(directory / 'split.json', data)
        atomic_json(path, manifest)
    return manifest


def csv_gpu_memory(gpu):
    used = subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-gpu=memory.used',
                                    '--format=csv,noheader,nounits'], text=True)
    return int(used.strip())


def ballot_path(directory, phase, cid):
    return directory / 'ballots' / phase / f'{cid:06d}.json'


def recover_batches(directory):
    """Recover any completed micro-wave interrupted during candidate checkpoint publication."""
    for batch in sorted((directory / 'batches').glob('*/*.json')):
        for record in read_json(batch)['records']:
            receipt = ballot_path(directory, batch.parent.name, record['id'])
            if not receipt.exists():
                atomic_json(receipt, record)
            elif read_json(receipt) != record:
                raise ValueError(f'Conflicting batch and candidate checkpoints for {receipt}')


def measure(runtime, directory, phase, cohort, begin, end, args):
    start = time.time()
    requests = [(c['id'], q, (c['seed'], c['sigma'])) for c in cohort for q in range(begin, end)]
    rows = runtime.generate_mixed('support', requests)
    finish = time.time()
    memory = runtime.memory_snapshot()
    records = []
    for index, candidate in enumerate(cohort):
        subset = rows[index * (end - begin):(index + 1) * (end - begin)]
        if [(r['member'], r['q']) for r in subset] != [(candidate['id'], q) for q in range(begin, end)]:
            raise ValueError('Decoder returned misaligned candidate ballots')
        records.append(candidate | {'rows': subset, 'start_unix_s': start, 'end_unix_s': finish,
                                    'allocated_gpu_s': (finish - start) / len(cohort), 'gpu': args.gpu,
                                    'invocation': args.invocation, 'discovery_batch_width': len(cohort), 'memory': memory})
    batch_id = '_'.join(str(r['id']) for r in records)
    atomic_json(directory / 'batches' / phase / f'{batch_id}.json', {'records': records, 'gpu_s': finish - start})
    for record in records:
        atomic_json(ballot_path(directory, phase, record['id']), record)
    print(f'{phase} candidates {[r["id"] for r in records]} / {len(rows)}q / {finish-start:.2f}s', flush=True)


def shard(args):
    directory = args.run_dir.resolve()
    contract, split = [read_json(directory / name) for name in ('contract.json', 'split.json')]
    while True:
        used = csv_gpu_memory(args.gpu)
        if used < 500:
            break
        print(f'GPU {args.gpu} occupied ({used} MiB); waiting to join', flush=True)
        time.sleep(30)
    runtime = LoRARuntime(contract, split)
    trace = directory / 'runtime' / f'{args.invocation}_{args.slot}.json'
    event = {'setup_s': runtime.setup_s, 'dense_snapshot': False, 'gpu': args.gpu,
             'vllm': runtime.vllm_version, 'memory': runtime.memory_snapshot()}
    atomic_json(trace, event)
    for phase in ('s1', 's2', 's3', 'random'):
        plan = directory / 'plans' / f'{phase}.json'
        while not plan.exists():
            time.sleep(1)
        data = read_json(plan)
        begin, end = data['q_range']
        items = data['candidates']
        ordered = [c for offset in range(args.shards) for c in items[(args.slot + offset) % args.shards::args.shards]]
        lock_dir = directory / 'claims' / phase
        lock_dir.mkdir(parents=True, exist_ok=True)
        index = 0
        while index < len(ordered):
            with ExitStack() as group_locks:
                cohort = []
                while index < len(ordered) and len(cohort) < contract['discovery_width']:
                    candidate = ordered[index]
                    index += 1
                    target = ballot_path(directory, phase, candidate['id'])
                    if target.exists():
                        continue
                    lock = group_locks.enter_context((lock_dir / f'{candidate["id"]:06d}.lock').open('a'))
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if not target.exists():
                        cohort.append(candidate)
                if cohort:
                    measure(runtime, directory, phase, cohort, begin, end, args)
        event['base_audit'] = runtime.verify_base()
        event['memory'] = runtime.memory_snapshot()
        event['last_completed_worker_phase'] = phase
        atomic_json(trace, event)


def phase_result(directory, stage, roster, begin, end, processes, mock):
    path = directory / 'plans' / f'{stage}.json'
    plan = {'q_range': [begin, end], 'candidates': roster}
    if path.exists() and read_json(path) != plan:
        raise ValueError(f'Inconsistent resumed stage {stage}')
    atomic_json(path, plan)
    ids = [c['id'] for c in roster]
    if mock:
        for candidate in roster:
            cid = candidate['id']
            receipt = ballot_path(directory, stage, cid)
            if not receipt.exists():
                rows = [{'q': q, 'member': cid, 'reward': float((cid + q) % 3 == 0),
                         'correct': (cid + q) % 3 == 0, 'tokens': 4, 'prompt_tokens': 7}
                        for q in range(begin, end)]
                atomic_json(receipt, candidate | {'rows': rows, 'allocated_gpu_s': 1., 'start_unix_s': 1.,
                                                 'end_unix_s': 2., 'gpu': cid % 2})
    previous = None
    while True:
        records = load_records(directory, stage, ids, begin, end)
        if len(records) != previous:
            atomic_json(directory / 'progress.json', {'phase': stage, 'done': len(records), 'total': len(ids)})
            previous = len(records)
        if len(records) == len(ids):
            for item in roster:
                ledger = records[item['id']]
                if (ledger['seed'], ledger['sigma']) != (item['seed'], item['sigma']):
                    raise ValueError(f'Candidate descriptor mismatch in {stage}')
            return list(records.values())
        for process in processes:
            if process.poll() not in (None, 0):
                raise RuntimeError(f'Shard {process.pid} exited with status {process.returncode} in {stage}')
        if processes and all(p.poll() is not None for p in processes):
            raise RuntimeError(f'All shards exited before {stage} was complete')
        time.sleep(2)


def run(args):
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'coordinator.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_locked(args, directory)


def run_locked(args, directory):
    contract = prepare(args)
    if (directory / 'discovery.json').exists():
        print('FORMAL_LORA_DISCOVERY_DONE (already complete)', flush=True)
        return
    recover_batches(directory)
    if not args.mock and (len(args.gpus) != 2 or len(set(args.gpus)) != 2):
        raise ValueError('Formal LoRA discovery requires two distinct GPU indices')
    processes, logs = [], []
    invocation = str(time.time_ns())
    try:
        if not args.mock:
            for slot, gpu in enumerate(args.gpus):
                log = (directory / f'shard-{slot}.log').open('a', buffering=1)
                logs.append(log)
                command = [sys.executable, '-u', __file__, 'shard', '--run-dir', str(directory),
                           '--slot', str(slot), '--shards', str(len(args.gpus)), '--gpu', str(gpu),
                           '--invocation', invocation]
                env = os.environ | {'CUDA_VISIBLE_DEVICES': str(gpu), 'VLLM_USE_V1': '0'}
                processes.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True))
        roster = candidates(contract['population'], contract['seed'])
        collected = {c['id']: [] for c in roster}
        phases = []
        begin = 0
        for i, end in enumerate(contract['sizes']):
            measured = phase_result(directory, f's{i+1}', roster, begin, end, processes, args.mock)
            phases.append(measured)
            for record in measured:
                collected[record['id']].extend(record['rows'])
            roster = rank(roster, collected)
            if i < len(contract['keep']):
                roster = roster[:contract['keep'][i]]
            begin = end
        primary = arm_summary(phases, roster, collected)
        atomic_json(directory / 'primary.json', primary)
        random_roster = candidates(contract['random_pool_size'], contract['seed'] + 100_003)
        random_stage = phase_result(directory, 'random', random_roster, 0, begin, processes, args.mock)
        random_rows = {row['id']: row['rows'] for row in random_stage}
        pool = arm_summary([random_stage], rank(random_roster, random_rows), random_rows)
        assert primary['candidate_question_pairs'] == contract['primary_pair_budget']
        assert 0 <= primary['candidate_question_pairs'] - pool['candidate_question_pairs'] < begin
        output = {'primary': primary, 'random_pool': pool}
        atomic_json(directory / 'discovery.json', output)
        atomic_json(directory / 'progress.json', {'phase': 'discovery_complete'})
        print('FORMAL_LORA_DISCOVERY_DONE', flush=True)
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
    subcommands = parser.add_subparsers(dest='command', required=True)
    coordinator = subcommands.add_parser('run')
    coordinator.add_argument('--run-dir', type=Path, required=True)
    coordinator.add_argument('--split', type=Path, required=True)
    coordinator.add_argument('--model', type=Path, required=True)
    coordinator.add_argument('--official-checkout', type=Path, required=True)
    coordinator.add_argument('--gpus', type=int, nargs='+', default=[0, 1])
    coordinator.add_argument('--seed', type=int, default=2861)
    coordinator.add_argument('--population', type=int, default=256)
    coordinator.add_argument('--sizes', type=int, nargs=3, default=[16, 48, 120])
    coordinator.add_argument('--keep', type=int, nargs=2, default=[128, 48])
    coordinator.add_argument('--rank', type=int, choices=(4, 8), default=8)
    coordinator.add_argument('--family', choices=('gaussian', 'speclr'), default='gaussian')
    coordinator.add_argument('--layer-fraction', type=float, default=.25)
    coordinator.add_argument('--gpu-util', type=float, default=.80)
    coordinator.add_argument('--max-num-seqs', type=int, default=48)
    coordinator.add_argument('--max-model-len', type=int, default=2048)
    coordinator.add_argument('--max-num-batched-tokens', type=int, default=4096)
    coordinator.add_argument('--max-loras', type=int, default=4)
    coordinator.add_argument('--max-tokens', type=int, default=1024)
    coordinator.add_argument('--discovery-width', type=int, default=2)
    coordinator.add_argument('--mock', action='store_true')
    worker = subcommands.add_parser('shard')
    worker.add_argument('--run-dir', type=Path, required=True)
    for key in ('slot', 'shards', 'gpu'):
        worker.add_argument(f'--{key}', type=int, required=True)
    worker.add_argument('--invocation', required=True)
    args = parser.parse_args()
    def handle_signal(signum, _):
        raise KeyboardInterrupt(f'Interrupted by signal {signum}; completed batches stay on disk')

    signal.signal(signal.SIGTERM, handle_signal)
    (run if args.command == 'run' else shard)(args)


if __name__ == '__main__':
    main()
