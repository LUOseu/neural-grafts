#!/usr/bin/env python3
"""Capture matched frozen-base and rank-8 Countdown continuations on dev."""

import argparse
from pathlib import Path
import subprocess
import time

import numpy as np

from formal_discovery import atomic_json, digest, read_json
from formal_lora_runtime import LoRARuntime
from weighted_vote_replay import tandem_order


class RawLoRARuntime(LoRARuntime):
    def generate(self, split_name, assignments, temperature=0., perturbation=None, stream=0, max_tokens=None):
        """Record the same inference fields as LoRARuntime plus completion evidence."""
        prompts = [self.prompts[split_name][q] for _, q in assignments]
        sampling = [self.sampling(
            temperature=temperature, top_p=.95 if temperature else 1.0,
            seed=(self.contract['seed'] + stream * 10**7 + slot * 10**4 + q) % (2**31),
            max_tokens=self.contract['max_tokens'] if max_tokens is None else max_tokens,
        ) for slot, q in assignments]
        adapter = self.adapter_request(perturbation)
        outputs = self.engine.generate(prompts, sampling, lora_request=adapter, use_tqdm=False)
        if len(outputs) != len(assignments):
            raise RuntimeError('Incomplete raw continuation batch')
        return [self.ballot_row(slot, q, output, self.split[split_name][q])
                for (slot, q), output in zip(assignments, outputs)]

    def ballot_row(self, slot, q, output, question):
        prediction = output.outputs[0]
        answer, correct, reward = self.score(prediction.text, question)
        ids = list(prediction.token_ids)
        return {'q': q, 'member': slot, 'answer': answer, 'correct': correct, 'reward': reward,
                'tokens': len(ids), 'prompt_tokens': len(output.prompt_token_ids), 'text': prediction.text,
                'token_ids': ids, 'finish_reason': prediction.finish_reason, 'stop_reason': prediction.stop_reason}


def experiment_arms(roster):
    return {
        'base_t03': {'temperature': .3, 'members': [None] * len(roster), 'mechanism': 'token_sampling'},
        'base_t07': {'temperature': .7, 'members': [None] * len(roster), 'mechanism': 'token_sampling'},
        'lora_t0': {'temperature': 0., 'members': roster, 'mechanism': 'weight_only'},
        'lora_t03': {'temperature': .3, 'members': roster, 'mechanism': 'weight_and_token'},
    }


def freeze_probe(source, out):
    """Use the first 128 pre-scheduled discovery IDs and only their Stage-1 support ballots."""
    contract, split = [read_json(source / name) for name in ('contract.json', 'split.json')]
    plan = read_json(source / 'plans/s1.json')
    candidates = sorted(plan['candidates'], key=lambda member: member['id'])[:128]
    q_start, q_stop = plan['q_range']
    if len(candidates) != 128 or len(split['dev']) != 64 or contract['rank'] != 8:
        raise ValueError('Expected 128 pre-scheduled candidates, 64 dev questions and rank 8')
    archive = []
    source_receipts = {}
    for member in candidates:
        path = source / 'ballots/s1' / f'{member["id"]:06d}.json'
        record = read_json(path)
        rows = record['rows']
        if not all(record[k] == member[k] for k in ('id', 'seed', 'sigma')) or [r['q'] for r in rows] != list(range(q_start, q_stop)):
            raise ValueError(f'Mismatched Stage-1 receipt {path}')
        source_receipts[path.name] = digest(path)
        archive.append([row['correct'] for row in rows])
    correct = np.asarray(archive, dtype=bool)
    roster = [candidates[int(i)] for i in tandem_order(correct, 8)]
    settings = {
        'version': 1, 'split': 'dev', 'questions': len(split['dev']), 'stream': 37,
        'question_shards': [list(range(offset, len(split['dev']), 2)) for offset in range(2)],
        'selection': 'Tandem-8 from the first 128 Stage-1 scheduled IDs on 16 support items',
        'stage1_candidate_count': len(candidates), 'stage1_support_range': plan['q_range'],
        'source': str(source), 'source_split_sha256': digest(source / 'split.json'),
        'original_split_sha256': contract['split_sha256'], 'source_contract_sha256': digest(source / 'contract.json'),
        'source_plan_sha256': digest(source / 'plans/s1.json'), 'source_receipt_sha256': source_receipts,
        'max_tokens': contract['max_tokens'], 'prompt_sha256': contract['handler_sha256'],
        'runtime_sha256': digest(Path(__file__).resolve()), 'arms': experiment_arms(roster),
    }
    settings_path = out / 'settings.json'
    if settings_path.exists():
        if read_json(settings_path) != settings:
            raise ValueError('Frozen probe settings changed')
    else:
        atomic_json(settings_path, settings)
    return settings


def run(source, out, arm_names, gpu, shard):
    settings = read_json(out / 'settings.json')
    contract, split = [read_json(source / name) for name in ('contract.json', 'split.json')]
    if settings['source_contract_sha256'] != digest(source / 'contract.json') or settings['source_split_sha256'] != digest(source / 'split.json'):
        raise ValueError('Discovery source contract or split changed')
    if settings['runtime_sha256'] != digest(Path(__file__).resolve()):
        raise ValueError('Frozen probe code changed')
    use = subprocess.check_output(['nvidia-smi', f'--id={gpu}', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True)
    if int(use.strip()) >= 500:
        raise RuntimeError(f'GPU {gpu} is already occupied')
    questions = settings['question_shards'][shard]
    contract['adapter_dir'] = str((out.parent.parent / 'blackbox_probe_adapters').resolve())
    status_path = out / f'status_gpu{gpu}.json'
    atomic_json(status_path, {'state': 'STARTING', 'gpu': gpu, 'arms': arm_names})
    runtime = RawLoRARuntime(contract, split)
    done = 0
    total = sum(len(settings['arms'][name]['members']) for name in arm_names)
    for name in arm_names:
        arm = settings['arms'][name]
        for slot, descriptor in enumerate(arm['members']):
            path = out / name / f'part{shard}' / f'{slot:02d}.json'
            if not path.exists():
                perturb = (descriptor['seed'], descriptor['sigma']) if descriptor else None
                start = time.perf_counter()
                rows = runtime.generate('dev', [(slot, q) for q in questions],
                                        temperature=arm['temperature'], perturbation=perturb, stream=settings['stream'])
                atomic_json(path, {'arm': name, 'slot': slot, 'descriptor': descriptor, 'gpu': gpu,
                                   'temperature': arm['temperature'], 'elapsed_s': time.perf_counter() - start,
                                   'rows': rows})
            done += 1
            atomic_json(status_path, {'state': 'RUNNING', 'gpu': gpu, 'arms': arm_names, 'done': done, 'total': total,
                                      'current': name, 'latest_slot': slot})
    atomic_json(status_path, {'state': 'COMPLETE', 'gpu': gpu, 'arms': arm_names, 'done': done, 'total': total,
                              'setup_s': runtime.setup_s, 'base_verification': runtime.verify_base()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'run'))
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--gpu', type=int)
    parser.add_argument('--shard', type=int, choices=(0, 1))
    parser.add_argument('--arms', nargs='+', choices=tuple(experiment_arms([])))
    args = parser.parse_args()
    if args.command == 'prepare':
        freeze_probe(args.source.resolve(), args.out.resolve())
    else:
        if args.gpu is None or args.shard is None or not args.arms:
            parser.error('run requires --gpu, --shard and --arms')
        run(args.source.resolve(), args.out.resolve(), args.arms, args.gpu, args.shard)


if __name__ == '__main__':
    main()
