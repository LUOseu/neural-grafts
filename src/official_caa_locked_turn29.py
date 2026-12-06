"""One-shot locked MATH Level 5 inference on the pinned official CAA path."""

import argparse
from hashlib import sha256
import math
import os
from pathlib import Path
from time import perf_counter, time_ns

import numpy as np

from formal_discovery import atomic_json, digest, read_json
import math_pilot_data as math_grader
from math_pilot_data import grade
import official_caa_qwen as author_bridge


CAA_SETTINGS = {
    'arms': ['base', 'positive', 'negative'], 'layer': 14, 'max_new_tokens': 2048, 'draws_per_question': 1,
    'seed_base': 2861, 'seed_scheme': 'sha256-63:thrift-turn29-caa:{seed_base}:{source_row_id}',
    'physical_gpu_uuid': 'GPU-c2315efa-1eda-22b3-3fea-3afe285fa62a',
}
VECTOR_SHA = 'c5448db59add3ae58c22802a9c77c295e879a480b2d87d5606248e4f42f38047'
ARCHIVE_SHA = '07629943cbdbf9a82ba3a2afe1dedc8154dc7f7f49fb4f58c95b1f1f149d3900'
BRIDGE_SHA = '6b87839767d6f78b01d40b3501ec0b2b1fa6be4b5883044d440fc3a47c6ba2a0'
MODEL_SHA = '7463bb0ea78315365e6c6b74de4e73bbcc8359dfb0c5a737584e077d42c0b03c'
GENERATION_SHA = '3a8f9087e486054c8a4a08dae2e5a3ba62e23da212b5b8c08bc42cb983c3459f'
GRADER_SHA = '0f08975e4951d5ddf09911363bcdd431b31aea1097d5354710633dc644da19c9'


def frozen_rows(freeze, expected_freeze_sha, manifest):
    if digest(freeze) != expected_freeze_sha:
        raise ValueError('Required signed freeze SHA does not match the protocol document')
    signed = read_json(freeze)
    frozen_caa = signed['contracts']['caa']
    if any(frozen_caa.get(field) != value for field, value in CAA_SETTINGS.items()):
        raise ValueError('The signed freeze CAA settings differ from this runner')
    runner = Path(__file__)
    hashes = {value for path, value in signed['artifact_sha256'].items() if Path(path).name == runner.name}
    if hashes and hashes != {digest(runner)}:
        raise ValueError('The locked CAA runner must match its signed artifact hash')
    if digest(manifest) != signed['locked_manifest_sha256']:
        raise ValueError('The isolated locked test manifest differs from the signed release')
    locked = read_json(manifest)
    rows = locked.get('test', [])
    ids = [row['source_row_id'] for row in rows]
    if (set(locked) != {'test', 'provenance'} or len(rows) != 256 or len(set(ids)) != 256
            or any(row['level'] != 5 for row in rows)):
        raise ValueError('Expected the frozen 256-question MATH Level 5 test-only manifest')
    return rows


def question_seed(source_row_id):
    payload = f'thrift-turn29-caa:{CAA_SETTINGS["seed_base"]}:{source_row_id}'.encode()
    return int.from_bytes(sha256(payload).digest()[:8], 'big') % (1 << 63)


def arm_metrics(rows, name):
    wall = [row['request_wall_s'] for row in rows]
    return {'variant': name, 'question_count': len(rows), 'wall_seconds': sum(wall),
            'gpu_hours_serial_requests': sum(wall) / 3600,
            'native_generate_seconds': sum(row['native_generate_s'] for row in rows),
            'offline_grading_seconds': sum(row['offline_grading_s'] for row in rows),
            'latency_p50_s': float(np.quantile(wall, .5)), 'latency_p95_s': float(np.quantile(wall, .95)),
            'generated_tokens': sum(row['generated_tokens'] for row in rows),
            'prompt_tokens': sum(row['prompt_tokens'] for row in rows),
            'at_token_cap_count': sum(row['at_token_cap'] for row in rows),
            'max_token_truncation_count': sum(row['max_token_truncation'] for row in rows),
            'eos_count': sum(row['ended_in_eos'] for row in rows),
            'normalized_correct': sum(row['normalized_correct'] for row in rows),
            'normalized_accuracy': sum(row['normalized_correct'] for row in rows) / len(rows),
            'strict_correct': sum(row['strict_correct'] for row in rows),
            'strict_accuracy': sum(row['strict_correct'] for row in rows) / len(rows), 'outcomes': rows}


def run_arm(bridge, prompt_tokens, torch, vector, rows, out, name, contract_sha, *, warm=None):
    generate = bridge.model.generate
    recorded = {}
    eos = np.atleast_1d(bridge.model.generation_config.eos_token_id).tolist()
    cap = CAA_SETTINGS['max_new_tokens']

    def record_generation(*args, **kwargs):
        if kwargs.get('top_k') != 1 or not bridge.model.generation_config.do_sample:
            raise ValueError('The native CAA top-k=1 generation call or archived sampling config changed')
        start = perf_counter()
        reply = generate(*args, **kwargs)
        torch.cuda.synchronize()
        recorded['native_generate_s'] = perf_counter() - start
        inp = kwargs['inputs'].shape[-1]
        tail = reply[0, inp:].detach().cpu().tolist()
        recorded.update(prompt_tokens=int(inp), generated_tokens=len(tail), continuation_token_ids=tail,
                        ended_in_eos=bool(tail and tail[-1] in eos))
        return reply

    bridge.model.generate = record_generation
    outcomes = []
    try:
        for q, row in enumerate(rows):
            source_id = row['source_row_id']
            seed = question_seed(source_id)
            fields = {'variant': name, 'source_row_id': source_id, 'position': q, 'rng_seed': seed,
                      'contract_sha256': contract_sha}
            path = out/'receipts'/name/f'{q:03d}.json'
            if path.is_file():
                result = read_json(path)
                if any(result.get(field) != value for field, value in fields.items()):
                    raise ValueError('Existing receipt conflicts with the frozen question, seed, or arm')
            else:
                if warm is not None:
                    warm(vector, name)
                    warm = None
                start = perf_counter()
                torch.manual_seed(seed)
                tokens = prompt_tokens(row['messages']).to(bridge.device)
                bridge.reset_all()
                if vector is not None:
                    bridge.set_add_activations(CAA_SETTINGS['layer'], vector)
                recorded.clear()
                decoded = bridge.generate(tokens, max_new_tokens=cap)
                text = decoded.rsplit('<|im_start|>assistant\n', 1)[-1]
                text = text.replace('<|im_end|>', '').replace('<|endoftext|>', '').strip()
                request_wall = perf_counter() - start
                hit_cap = recorded['generated_tokens'] == cap
                start_grade = perf_counter()
                judged = grade(text, row)
                result = {**fields, **recorded, **judged, 'text': text, 'request_wall_s': request_wall,
                          'offline_grading_s': perf_counter() - start_grade, 'at_token_cap': hit_cap,
                          'max_token_truncation': hit_cap and not recorded['ended_in_eos']}
                atomic_json(path, result)
            outcomes.append(result)
            if (q + 1) % 8 == 0 or q + 1 == len(rows):
                print(f'{name} {q + 1}/{len(rows)}', flush=True)
    finally:
        bridge.model.generate = generate
        bridge.reset_all()
    return arm_metrics(outcomes, name)


def paired_compare(left, right, metric):
    a, b = left['outcomes'], right['outcomes']
    if [row['source_row_id'] for row in a] != [row['source_row_id'] for row in b]:
        raise ValueError('CAA paired statistics require identical frozen question order')
    delta = np.array([int(x[metric]) - int(y[metric]) for x, y in zip(a, b)])
    wins, losses = int((delta > 0).sum()), int((delta < 0).sum())
    n = wins + losses
    sampled = np.random.default_rng(CAA_SETTINGS['seed_base']).integers(0, len(delta), size=(10000, len(delta)))
    return {'delta_pp': float(delta.mean()*100), 'wins': wins, 'losses': losses,
            'two_sided_exact_p': min(1.0, 2 * sum(math.comb(n, i) for i in range(min(wins, losses)+1)) / (2**n)),
            'paired_95_pp': np.quantile(delta[sampled].mean(axis=1)*100, [.025, .975]).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ('freeze', 'manifest', 'checkout', 'model', 'archive', 'out'):
        parser.add_argument(f'--{path}', type=Path, required=True)
    parser.add_argument('--expected-freeze-sha256', required=True)
    parser.add_argument('--expected-runner-sha256', required=True)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    if digest(__file__) != args.expected_runner_sha256:
        raise ValueError('The staged Track 3 runner differs from its pinned launch artifact')
    rows = frozen_rows(args.freeze, args.expected_freeze_sha256, args.manifest)
    author_bridge.assert_source(args.checkout)
    if args.out.resolve() == args.archive.resolve():
        raise ValueError('The locked run output cannot be the completed development archive')
    summary_path, vector_path = args.archive/'summary.json', args.archive/'vector_14.pt'
    paths = {'bridge': (author_bridge.__file__, BRIDGE_SHA), 'model_config': (args.model/'config.json', MODEL_SHA),
             'model_generation_config': (args.model/'generation_config.json', GENERATION_SHA),
             'old_fit': (summary_path, ARCHIVE_SHA), 'vector': (vector_path, VECTOR_SHA),
             'grader': (math_grader.__file__, GRADER_SHA)}
    signed = read_json(args.freeze)
    for name in ('old_fit', 'vector', 'bridge', 'grader'):
        if paths[name][1] not in signed['artifact_sha256'].values():
            raise ValueError(f'{name} hash is missing from the signed Track 3 release')
    for name, (path, expected) in paths.items():
        if digest(path) != expected:
            raise ValueError(f'{name} differs from the archived official development path')
    prior = read_json(summary_path)
    contract = {**CAA_SETTINGS, 'role': 'official_CAA_track3_locked256', 'freeze_sha256': args.expected_freeze_sha256,
                'manifest_sha256': digest(args.manifest), 'upstream_commit': author_bridge.CAA_COMMIT,
                'runner_sha256': args.expected_runner_sha256,
                'source_sha256': {name: sha for name, (_, sha) in paths.items()},
                'sampler': {'author_top_k': 1, 'unchanged_pretrained_model_generation_config': True},
                'stored_vector_scales': {'base': 0, 'positive': 1, 'negative': -1}}
    contract_path = args.out/'contract.json'
    if contract_path.is_file() and read_json(contract_path) != contract:
        raise ValueError('The existing locked CAA contract is immutable')
    if not contract_path.is_file():
        atomic_json(contract_path, contract)
    contract_sha = digest(contract_path)
    complete = args.out/'summary.json'
    if args.verify_only or complete.is_file():
        if complete.is_file() and read_json(complete).get('contract_sha256') != contract_sha:
            raise ValueError('The completed result does not match the signed Track 3 contract')
        return
    gpu_uuid = CAA_SETTINGS['physical_gpu_uuid']
    if os.environ.get('CUDA_VISIBLE_DEVICES') != gpu_uuid or os.environ.get('THRIFT_LOCKED_GPU_UUID') != gpu_uuid:
        raise ValueError('Track 3 needs the leased BKS GPU3 physical CUDA UUID')
    start = perf_counter()
    bridge, _, prompt_tokens, torch = author_bridge.qwen_bridge(args.checkout, args.model, tiny_cpu=False, layers=(14,))
    if torch.cuda.device_count() != 1 or 'RTX 3090' not in torch.cuda.get_device_name(0):
        raise ValueError('Track 3 must run on one leased BKS RTX 3090')
    positive = torch.load(vector_path, map_location=bridge.device, weights_only=True)
    if positive.ndim != 1 or positive.numel() != bridge.model.config.hidden_size or positive.dtype != bridge.model.dtype:
        raise ValueError('The shipped official layer-14 vector cannot be injected unchanged')
    vectors = {'base': None, 'positive': positive, 'negative': -positive}
    config = bridge.model.generation_config
    if not config.do_sample or config.temperature != .7 or config.top_p != .8 or config.repetition_penalty != 1.05:
        raise ValueError('The upstream native Qwen generation settings were unexpectedly changed')
    torch.cuda.synchronize()
    launch_seconds = perf_counter() - start
    setup_path = args.out/'launch_costs'/f'{time_ns()}.json'
    warm_steps = []
    setup = {'model_load_and_vector_transfer_s': launch_seconds, 'warmup': warm_steps,
             'gpu_uuid': gpu_uuid, 'contract_sha256': contract_sha, 'devices': torch.cuda.device_count()}
    atomic_json(setup_path, setup)

    def warm(vector, name):
        start_warm = perf_counter()
        torch.manual_seed(CAA_SETTINGS['seed_base'])
        bridge.reset_all()
        if vector is not None:
            bridge.set_add_activations(CAA_SETTINGS['layer'], vector)
        tokens = prompt_tokens([{'role': 'user', 'content': 'Count from one to sixteen.'}]).to(bridge.device)
        bridge.generate(tokens, max_new_tokens=16)
        torch.cuda.synchronize()
        warm_steps.append({'variant': name, 'wall_s': perf_counter()-start_warm, 'max_new_tokens': 16})
        atomic_json(setup_path, setup)

    results = {name: run_arm(bridge, prompt_tokens, torch, vectors[name], rows, args.out, name, contract_sha, warm=warm)
               for name in CAA_SETTINGS['arms']}
    costs = [read_json(path) for path in sorted(setup_path.parent.glob('*.json'))]
    pairs = {'positive_vs_base': ('positive', 'base'), 'positive_vs_negative': ('positive', 'negative'),
             'negative_vs_base': ('negative', 'base')}
    comparisons = {name: {field: paired_compare(results[left], results[right], field)
                          for field in ('normalized_correct', 'strict_correct')} for name, (left, right) in pairs.items()}
    receipt = {'status': 'COMPLETE', 'scope': contract['role'], 'question_count': 256, 'contract_sha256': contract_sha,
               'freeze_sha256': args.expected_freeze_sha256, 'results': results, 'paired': comparisons,
               'costs': {'platform': 'BKS RTX 3090', 'native_batch_size': 1, 'support_fit_reused': True,
                         'support_fit_seconds_historical_one_time': prior['fit_seconds'],
                         'support_fit_gpu_hours_in_this_run': 0, 'setup_by_launch': costs,
                         'warm_request_seconds_definition': 'request includes seed, tokenization, transfer, reset, native synchronized generate and decode; grading and checkpoint I/O separate'}}
    atomic_json(complete, receipt)


if __name__ == '__main__':
    main()
