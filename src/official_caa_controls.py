"""Paired sign and random controls with a pinned official CAA inference path."""

import argparse
from hashlib import sha256
import math
from os import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from formal_discovery import atomic_json, digest, read_json
from math_pilot_data import grade
import official_caa_qwen as bridge_code


SEED = 271828
LAYER = 14
MAX_TOKENS = 2048
ALPHA = .05
CONTROLS = ('negative', 'random')
SENTINEL_ROWS = (5, 21, 37, 53)


def validate_dev(manifest):
    rows = manifest.get('dev', [])
    ids = [row['source_row_id'] for row in rows]
    if (set(manifest) != {'dev', 'provenance'} or len(ids) != 64 or len(set(ids)) != 64
            or any(row['level'] != 5 for row in rows)):
        raise ValueError('Expected frozen, isolated MATH L5 dev-only export with all 64 questions')
    return rows


def paired_contrast(positive, control, ids, *, score='normalized_correct'):
    if any([row['source_row_id'] for row in arm['outcomes']] != ids for arm in (positive, control)):
        raise ValueError('Both arms must follow the exact frozen development question order')
    wins, losses = [], []
    delta = []
    for left, right, source_id in zip(positive['outcomes'], control['outcomes'], ids):
        a, b = left[score], right[score]
        if type(a) is not bool or type(b) is not bool:
            raise ValueError(f'Invalid paired boolean judgment for {source_id}')
        delta.append(int(a) - int(b))
        if a and not b:
            wins.append(source_id)
        elif b and not a:
            losses.append(source_id)
    discordance = len(wins) + len(losses)
    probability = sum(math.comb(discordance, k) for k in range(len(wins), discordance + 1)) / (2 ** discordance)
    sampled = np.random.default_rng(SEED).integers(0, len(ids), size=(4000, len(ids)))
    interval = np.quantile(np.asarray(delta)[sampled].mean(axis=1) * 100, [.025, .975])
    change = 100 * sum(delta) / len(ids)
    return {'pair_count': len(ids), 'wins': len(wins), 'losses': len(losses), 'delta_pp': change,
            'win_qids': wins, 'loss_qids': losses, 'one_sided_exact_p': probability,
            'paired_question_bootstrap_95_pp': interval.tolist(), 'pass': change > 0 and probability < ALPHA}


def build_gate(positive, negative, random, ids, source):
    controls = dict(zip(CONTROLS, (negative, random)))
    contrasts = {name: paired_contrast(positive, arm, ids) for name, arm in controls.items()}
    return {'status': 'COMPLETE', 'eligible_for_compiler': all(row['pass'] for row in contrasts.values()),
            'source': source, 'contrasts': contrasts,
            'strict_secondary': {name: paired_contrast(positive, arm, ids, score='strict_correct')
                                 for name, arm in controls.items()},
            'gate_method': {'scope': 'all 64 frozen dev questions; locked untouched', 'score': 'normalized_correct',
                            'test': 'one-sided exact paired sign/McNemar on discordances', 'alpha': ALPHA,
                            'rule': 'positive superiority to both controls (intersection-union)',
                            'random_seed': SEED}}


def matched_random(vector, seed):
    target = np.asarray(vector, dtype=np.float64)
    length = np.linalg.norm(target)
    if target.ndim != 1 or not np.isfinite(length) or length <= 0:
        raise ValueError('Random matching requires a finite nonzero positive direction')
    draw = np.random.default_rng(seed).standard_normal(target.shape)
    return draw * (length / np.linalg.norm(draw))


def validated_source(archive, dev_path, model, *, regrade):
    dev = validate_dev(read_json(dev_path))
    report_path = archive/'summary.json'
    preflight_path = archive/'dispatch_preflight.json'
    vector = archive/'vector_14.pt'
    report, preflight = read_json(report_path), read_json(preflight_path)
    bridge_sha = digest(Path(bridge_code.__file__))
    if (report['status'] != 'COMPLETE' or report['role'] != 'dev_native_official_caa'
            or report['upstream_commit'] != bridge_code.CAA_COMMIT or report['bridge_sha256'] != bridge_sha
            or preflight['official_commit'] != bridge_code.CAA_COMMIT or preflight['bridge_sha256'] != bridge_sha
            or preflight['scope'] != 'dev_only_full64' or preflight['layers'] != [LAYER]
            or preflight['question_count'] != 64 or preflight['scale'] != 1 or report['scale'] != 1
            or preflight['max_tokens'] != MAX_TOKENS or report['fit_pairs'] != 39
            or preflight['support_pairs_sha256'] != report['support_pairs_sha256']
            or digest(dev_path) != report['dev_manifest_sha256']
            or digest(dev_path) != preflight['dev_manifest_sha256']
            or digest(vector) != report['vectors'][str(LAYER)]):
        raise ValueError('Positive CAA archive disagrees with the native dev64 contract')
    fields = ('config', 'generation_config')
    for name in fields:
        if digest(model/f'{name}.json') != preflight[f'model_{name}_sha256']:
            raise ValueError(f'Runtime model {name} differs from the archived positive run')
    arms = {row['variant']: row for row in report['results']}
    if set(arms) != {'base', f'caa_l{LAYER}'}:
        raise ValueError('Archived positive run lacks its same-path Base or CAA variant')
    ids = [row['source_row_id'] for row in dev]
    for arm in arms.values():
        if [row['source_row_id'] for row in arm['outcomes']] != ids:
            raise ValueError('Archived native arm differs from the frozen 64-question order')
        if regrade:
            for row, outcome in zip(dev, arm['outcomes']):
                actual = grade(outcome['text'], row)
                if any(actual[key] != outcome[key] for key in ('normalized_correct', 'strict_correct')):
                    raise ValueError(f'Recomputed positive archive labels differ for {row["source_row_id"]}')
    source = {'positive_summary_sha256': digest(report_path), 'positive_vector_sha256': digest(vector),
              'positive_preflight_sha256': digest(preflight_path), 'dev_manifest_sha256': digest(dev_path),
              'bridge_sha256': bridge_sha, 'official_commit': bridge_code.CAA_COMMIT,
              'model_config_sha256': preflight['model_config_sha256'],
              'model_generation_config_sha256': preflight['model_generation_config_sha256'],
              'support_pairs_sha256': report['support_pairs_sha256']}
    return dev, arms, vector, source


def control_vectors(torch, bridge, path):
    dtype = bridge.model.dtype
    positive = torch.load(path, map_location='cpu', weights_only=True).detach().to(dtype=dtype)
    if positive.ndim != 1 or positive.numel() != bridge.model.config.hidden_size:
        raise ValueError('Archived positive vector does not match the official CAA layer width')
    values = positive.double().numpy()
    random = torch.tensor(matched_random(values, SEED)).to(dtype=dtype)
    norm = positive.double().norm().item()
    random_norm = random.double().norm().item()
    # The upstream hook receives native BF16. Audit the actually injected vectors.
    if abs(random_norm / norm - 1) > .001:
        raise ValueError('Random norm differs after native dtype cast')
    vectors = {name: tensor.to(bridge.device) for name, tensor in zip(CONTROLS, (-positive, random))}
    hashes = {name: sha256(tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
              for name, tensor in vectors.items()}
    return vectors, {'positive_norm': norm, 'negative_norm': norm, 'random_effective_norm': random_norm,
                     'random_norm_ratio': random_norm / norm, 'vector_byte_sha256': hashes,
                     'random_cosine_to_positive': float(np.dot(values, random.double().numpy()) / (norm * random_norm)),
                     'random_seed': SEED, 'dtype': str(dtype)}


def save_control_vectors(torch, vectors, out):
    files = {}
    for label, vector in vectors.items():
        path = out/f'{label}_vector_14.pt'
        cpu = vector.detach().cpu().contiguous()
        if path.is_file():
            old = torch.load(path, map_location='cpu', weights_only=True)
            if not torch.equal(cpu, old) or cpu.dtype != old.dtype:
                raise ValueError(f'Frozen {label} CAA vector changed on resume')
        else:
            tmp = path.with_suffix('.tmp')
            torch.save(cpu, tmp)
            replace(tmp, path)
        files[label] = {'file': path.name, 'sha256': digest(path), 'shape': list(cpu.shape)}
    return files


def run_arm(bridge, prompt_tokens, vector, rows, out, label):
    generate = bridge.model.generate
    generation = {}
    eos_ids = np.atleast_1d(bridge.model.generation_config.eos_token_id).tolist()

    def record_generation(*args, **kwargs):
        output = generate(*args, **kwargs)
        new = int(output.shape[-1] - kwargs['inputs'].shape[-1])
        generation.update(generated_tokens=new, ended_in_eos=bool(new and output[0, -1].item() in eos_ids))
        return output

    bridge.model.generate = record_generation
    outcomes = []
    try:
        for q, row in enumerate(rows):
            path = out/'receipts'/label/f'{q:03d}.json'
            if path.is_file():
                result = read_json(path)
                if result['source_row_id'] != row['source_row_id'] or result['variant'] != label:
                    raise ValueError('Refusing to resume a control with mismatched question or arm')
            else:
                start = perf_counter()
                tokens = prompt_tokens(row['messages']).to(bridge.device)
                bridge.reset_all()
                if vector is not None:
                    bridge.set_add_activations(LAYER, vector)
                generation.clear()
                text = bridge.generate(tokens, max_new_tokens=MAX_TOKENS)
                continuation = text.rsplit('<|im_start|>assistant\n', 1)[-1]
                continuation = continuation.replace('<|im_end|>', '').replace('<|endoftext|>', '').strip()
                result = {'source_row_id': row['source_row_id'], 'text': continuation, 'variant': label,
                          'at_token_cap': generation['generated_tokens'] == MAX_TOKENS,
                          'max_token_truncation': generation['generated_tokens'] == MAX_TOKENS and not generation['ended_in_eos'],
                          **generation, **grade(continuation, row)}
                result['request_wall_s'] = perf_counter() - start
                atomic_json(path, result)
            outcomes.append(result)
            print(f'{label} {len(outcomes)}/{len(rows)}', flush=True)
    finally:
        bridge.model.generate = generate
        bridge.reset_all()
    seconds = sum(row['request_wall_s'] for row in outcomes)
    return {'variant': label, 'question_count': len(outcomes), 'wall_seconds': seconds,
            'gpu_hours_serial_requests': seconds / 3600,
            'generated_tokens': sum(row['generated_tokens'] for row in outcomes),
            'at_token_cap_count': sum(row['at_token_cap'] for row in outcomes),
            'max_token_truncation_count': sum(row['max_token_truncation'] for row in outcomes),
            'eos_count': sum(row['ended_in_eos'] for row in outcomes),
            'normalized_correct': sum(row['normalized_correct'] for row in outcomes),
            'strict_correct': sum(row['strict_correct'] for row in outcomes), 'outcomes': outcomes}


def run_sentinel(bridge, prompt_tokens, vectors, dev, archive, out):
    sample = [dev[q] for q in SENTINEL_ROWS]
    summary = {}
    for label, vector in (('base', None), (f'caa_l{LAYER}', -vectors['negative'])):
        replay = run_arm(bridge, prompt_tokens, vector, sample, out, label)
        old = [archive[label]['outcomes'][q] for q in SENTINEL_ROWS]
        comparisons = []
        for a, b in zip(old, replay['outcomes']):
            comparisons.append({'source_row_id': a['source_row_id'], 'exact_text_match': a['text'] == b['text'],
                                'whitespace_normalized_text_match': a['text'].split() == b['text'].split(),
                                'tokens_match': a['generated_tokens'] == b['generated_tokens'],
                                'normalized_correct_match': a['normalized_correct'] == b['normalized_correct'],
                                'old_tokens': a['generated_tokens'], 'new_tokens': b['generated_tokens']})
        summary[label] = {'same_64_dev_archive_indices': list(SENTINEL_ROWS), 'comparisons': comparisons,
                          'replay': replay}
    atomic_json(out/'summary.json', {'status': 'COMPLETE', 'scope': 'runtime replay descriptive sentinel',
                                     'gate_uses_sentinel': False, 'arms': summary})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('checkout', 'model', 'dev', 'positive', 'out'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    if args.positive.resolve() == args.out.resolve():
        raise ValueError('Control output cannot overwrite the positive archive')
    bridge_code.assert_source(args.checkout)
    dev, archive, vector, source = validated_source(args.positive, args.dev, args.model, regrade=True)
    positive = archive[f'caa_l{LAYER}']
    config = {'source': source, 'scope': 'dev64_two_caa_controls', 'layer': LAYER, 'positive_scale': 1,
              'negative_scale': -1, 'max_new_tokens': MAX_TOKENS, 'seed': SEED, 'runner_sha256': digest(Path(__file__)),
              'sampler': 'official LlamaWrapper.generate with top_k=1; pretrained model generation_config unchanged',
              'pairing': 'same frozen normalized dev outcomes, compare positive archive to both controls',
              'runtime_sentinel_indices': list(SENTINEL_ROWS)}
    path = args.out/'contract.json'
    if path.is_file() and read_json(path) != config:
        raise ValueError('Refusing to change an existing control run contract')
    atomic_json(path, config)
    if args.preflight_only or (args.out/'control_gate.json').is_file():
        return 0
    start = perf_counter()
    bridge, _, prompt_tokens, torch = bridge_code.qwen_bridge(args.checkout, args.model, tiny_cpu=False, layers=(LAYER,))
    startup = perf_counter() - start
    vectors, norms = control_vectors(torch, bridge, vector)
    norms['archived_vectors'] = save_control_vectors(torch, vectors, args.out)
    vectors_path = args.out/'control_vector_audit.json'
    if vectors_path.is_file() and read_json(vectors_path) != norms:
        raise ValueError('Frozen negative or random vector changed on resume')
    atomic_json(vectors_path, norms)
    sentinel_path = args.out/'sentinel'/'summary.json'
    if not sentinel_path.is_file():
        run_sentinel(bridge, prompt_tokens, vectors, dev, archive, args.out/'sentinel')
    controls = {label: run_arm(bridge, prompt_tokens, vectors[label], dev, args.out, label) for label in CONTROLS}
    result = {'status': 'COMPLETE', 'scope': 'dev_only_serial_native_caa_controls', 'source': source,
              'startup_s_this_launch': startup, 'contract_sha256': digest(path), 'control_vectors': norms,
              'sentinel_summary_sha256': digest(sentinel_path),
              'positive_reused': {**{k: positive[k] for k in ('variant', 'question_count', 'wall_seconds',
                   'generated_tokens', 'normalized_correct', 'strict_correct')},
                   'at_token_cap_count': sum(row['generated_tokens'] == MAX_TOKENS for row in positive['outcomes']),
                   'max_token_truncation_count': None}, 'results': controls}
    atomic_json(args.out/'summary.json', result)
    gate = build_gate(positive, controls['negative'], controls['random'], [r['source_row_id'] for r in dev], source)
    atomic_json(args.out/'control_gate.json', gate | {'controls_summary_sha256': digest(args.out/'summary.json')})
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
