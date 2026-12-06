#!/usr/bin/env python3
"""Write q/v PEFT FP32 merges as pinned, thin, index-aware native overlays."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile
from time import perf_counter

from formal_discovery import atomic_json, read_json

KEY = re.compile(r'^(?:base_model\.model\.)?(model\.layers\.(\d+)\.self_attn\.(q_proj|v_proj))'
                 r'\.lora_([AB])(?:\.default)?\.weight$')
NATIVE_KEY = re.compile(r'^model\.layers\.(\d+)\.self_attn\.(q_proj|v_proj)\.weight$')
MANIFEST = 'overlay_manifest.json'
INDEX = 'model.safetensors.index.json'
PATCH = 'merged-qv.safetensors.delta'
AUX = ('config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json',
       'merges.txt', 'vocab.json', 'special_tokens_map.json', 'chat_template.jinja')


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def parse_lora_key(name):
    match = KEY.fullmatch(name)
    if not match:
        raise ValueError(f'Unexpected non-q/v LoRA key {name}')
    module, layer, projection, part = match.groups()
    return module + '.weight', part, int(layer), projection


def validate_layers(keys, total_layers, depth):
    projections = set()
    for key in keys:
        match = NATIVE_KEY.fullmatch(key)
        if not match:
            raise ValueError(f'Unexpected native q/v key {key}')
        layer, projection = match.groups()
        projections.add((int(layer), projection))
    begin = {'full': 0, 'last2': total_layers - 2, 'last4': total_layers - 4}[depth]
    layers = range(begin, total_layers)
    if begin < 0 or projections != {(layer, p) for layer in layers for p in ('q_proj', 'v_proj')}:
        raise ValueError(f'The adapter does not contain exactly the two q/v projections of each {depth} layer')
    return list(layers)


def overlay_inventory(weight_map, keys_by_file):
    seen, plan = set(), []
    if set(weight_map.values()) != set(keys_by_file):
        raise ValueError('Overlay file inventory does not match the tensor index')
    for filename, keys in keys_by_file.items():
        if len(set(keys)) != len(keys) or set(keys) - weight_map.keys():
            raise ValueError(f'Unexpected or repeated physical tensor name in {filename}')
        selected = [name for name in keys if weight_map[name] == filename]
        if set(selected) & seen:
            raise ValueError(f'Tensor would be loaded twice from {filename}')
        seen.update(selected)
        plan.append((filename, selected))
    if seen != weight_map.keys():
        raise ValueError('Some declared tensors are missing from the declared shard')
    return plan


def metadata(path):
    p = Path(path).resolve(strict=True)
    with p.open('rb') as data:
        length = int.from_bytes(data.read(8), 'little')
        if not 2 <= length <= 100_000_000:
            raise ValueError(f'Invalid safetensors record at {p}')
        header = data.read(length)
    keys = [key for key in json.loads(header) if key != '__metadata__']
    status = p.stat()
    return {'resolved_path': str(p), 'bytes': status.st_size, 'mtime_ns': status.st_mtime_ns,
            'header_sha256': hashlib.sha256(header).hexdigest(), 'keys': keys}


def tensor_sha256(tensor):
    import torch

    raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(raw)).hexdigest()


def factor_pattern(mapping, key, default):
    module = key.removesuffix('.weight')
    names = [name for name in mapping if module == name or module.endswith('.' + name)]
    return mapping[max(names, key=len)] if names else default


def adapter_plan(adapter, base, layers, depth, scale):
    from safetensors import safe_open

    path = adapter / 'adapter_config.json'
    config = read_json(path)
    if (config['peft_type'] != 'LORA' or set(config['target_modules']) != {'q_proj', 'v_proj'}
            or config['bias'] != 'none' or any(config.get(name) for name in (
                'fan_in_fan_out', 'use_dora', 'lora_bias', 'modules_to_save', 'layer_replication',
                'trainable_token_indices'))
            or Path(config['base_model_name_or_path']).resolve() != base):
        raise ValueError('Expected the same base and plain q/v LoRA with no other trainable components')
    if not math.isfinite(scale) or scale < 0.:
        raise ValueError('Require finite nonnegative external calibration scale')
    weights = adapter / 'adapter_model.safetensors'
    parts = {}
    with safe_open(weights, framework='pt', device='cpu') as data:
        for source_key in data.keys():
            native, role, _, _ = parse_lora_key(source_key)
            targets = parts.setdefault(native, {})
            if role in targets:
                raise ValueError(f'Repeated adapter factor for {native}: {role}')
            targets[role] = source_key
    used_layers = validate_layers(parts, layers, depth)
    if config.get('layers_to_transform') is not None and sorted(config['layers_to_transform']) != used_layers:
        raise ValueError('PEFT declared layers differ from actual adapter projection keys')
    for native, records in parts.items():
        if set(records) != {'A', 'B'}:
            raise ValueError(f'LoRA rank factors are incomplete for {native}')
        rank = int(factor_pattern(config.get('rank_pattern', {}), native, config['r']))
        alpha = float(factor_pattern(config.get('alpha_pattern', {}), native, config['lora_alpha']))
        if rank < 1 or not math.isfinite(alpha) or alpha < 0.:
            raise ValueError(f'Invalid PEFT rank or alpha for {native}')
        records.update(rank=rank, alpha=alpha, coefficient=scale * alpha / (
                       math.sqrt(rank) if config.get('use_rslora') else rank))
    return path, weights, used_layers, parts


def merge_projection(torch, old, a, b, coefficient, block_rows=512):
    if (old.dtype != torch.bfloat16 or a.ndim != 2 or b.ndim != 2
            or (b.shape[0], a.shape[1]) != tuple(old.shape) or a.shape[0] != b.shape[1]
            or not torch.isfinite(a).all() or not torch.isfinite(b).all()):
        raise ValueError('Invalid BF16 base or incompatible nonfinite LoRA projection')
    a, b = a.float(), b.float()
    output = torch.empty_like(old)
    error_sum = 0.
    max_error = delta_sq = 0.
    changed = 0
    for begin in range(0, len(old), block_rows):
        end = min(begin + block_rows, len(old))
        change = (b[begin:end] @ a) * coefficient
        full = old[begin:end].float() + change
        cast = full.to(torch.bfloat16)
        error = cast.float() - full
        output[begin:end].copy_(cast)
        max_error = max(max_error, float(error.abs().max()))
        error_sum += float(error.square().sum())
        delta_sq += float(change.square().sum())
        changed += int((old[begin:end] != cast).sum())
    return output, {'max_abs_bf16_rounding': max_error, 'rmse_bf16_rounding': math.sqrt(error_sum / old.numel()),
                    'fp32_delta_rms': math.sqrt(delta_sq / old.numel()), 'changed_elements': changed,
                    'elements': old.numel()}


def staged_overlay(base, adapter, out, depth, scale=1., *, plan_builder=adapter_plan,
                   publication_guard=None, allowed_model_types=('qwen2',)):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    base, adapter = Path(base).resolve(strict=True), Path(adapter).resolve(strict=True)
    out = Path(out).absolute() if out is not None else None
    model = read_json(base / 'config.json')
    if model['model_type'] not in allowed_model_types:
        raise ValueError('The model family is outside this physical merge contract')
    conf, weights, layers, parts = plan_builder(adapter, base, model['num_hidden_layers'], depth, scale)
    base_index = read_json(base / INDEX)
    original = base_index['weight_map']
    if not parts.keys() <= original.keys():
        raise ValueError('At least one adapter target is absent from the original model')
    wanted = {'base': str(base), 'base_index_sha256': file_sha256(base / INDEX),
              'base_config_sha256': file_sha256(base/'config.json'), 'adapter': str(adapter),
              'adapter_config_sha256': file_sha256(conf), 'adapter_tensor_sha256': file_sha256(weights),
              'depth': depth, 'scale_multiplier': scale, 'layers': layers}
    if out is not None and out.exists():
        details = read_json(out / MANIFEST)
        if details['inputs'] != wanted:
            raise ValueError('Refusing to alter a previously staged overlay')
        verify_overlay(out)
        if publication_guard is not None:
            publication_guard(details['targets'])
        return details
    base_shards = sorted(set(original.values()))
    if any(Path(name).name != name or not name.endswith('.safetensors') for name in base_shards):
        raise ValueError('Expected simple original checkpoint shard names')
    original_sidecars = {name: metadata(base / name) for name in base_shards}
    if set().union(*(set(r['keys']) for r in original_sidecars.values())) != original.keys():
        raise ValueError('Original shard headers and index do not match')
    footprints, merged = {}, {}
    start = perf_counter()
    torch.set_float32_matmul_precision('highest')
    with safe_open(weights, framework='pt', device='cpu') as adapter_tensors, torch.no_grad():
        for filename in base_shards:
            keys = [key for key in parts if original[key] == filename]
            if not keys:
                continue
            with safe_open(base / filename, framework='pt', device='cpu') as state:
                for key in sorted(keys):
                    factors = parts[key]
                    old = state.get_tensor(key)
                    a, b = (adapter_tensors.get_tensor(factors[role]) for role in ('A', 'B'))
                    if a.shape[0] != factors['rank']:
                        raise ValueError(f'Actual and configured LoRA ranks differ for {key}')
                    patch, record = merge_projection(torch, old, a, b, factors['coefficient'])
                    footprints[key] = factors | record | {'shape': list(old.shape), 'original_shard': filename}
                    if out is not None:
                        merged[key] = patch
                        footprints[key].update(base_tensor_sha256=tensor_sha256(old),
                                               merged_tensor_sha256=tensor_sha256(patch))
    if publication_guard is not None:
        publication_guard(footprints)
    if out is None:
        return {'status': 'ASSESSMENT_ONLY', 'inputs': wanted, 'targets': footprints,
                'generation_cpu_wall_s': perf_counter() - start}
    out.parent.mkdir(parents=True, exist_ok=True)
    # Keep the normal extension out of the symlink set so stock loading fails
    # rather than silently reading a duplicate, stale parameter.
    files = {name + '.base': value for name, value in original_sidecars.items()}
    mapping = {key: PATCH if key in parts else filename + '.base' for key, filename in original.items()}
    if set(mapping.values()) != files.keys() | {PATCH} or any(
            mapping[key] != original[key] + '.base' for key in mapping.keys() - parts.keys()):
        raise ValueError('Untargeted parameters may not be routed through the FP32 overlay')
    with tempfile.TemporaryDirectory(prefix='.turn39-overlay-', dir=out.parent) as temp:
        stage = Path(temp) / 'weights'
        stage.mkdir()
        for name, record in files.items():
            (stage / name).symlink_to(record['resolved_path'])
        for name in AUX:
            if (base / name).is_file():
                (stage / name).symlink_to(base / name)
        save_file(merged, str(stage / PATCH), metadata={'format': 'pt'})
        atomic_json(stage / INDEX, base_index | {'weight_map': mapping})
        overlay_inventory(mapping, {**{name: row['keys'] for name, row in files.items()}, PATCH: list(merged)})
        proof = {'status': 'COMPLETE', 'inputs': wanted, 'base_files': files, 'targets': footprints,
                 'auxiliary_source_hashes': {name: file_sha256(stage/name) for name in AUX if (stage/name).is_file()},
                 'overlay_index_sha256': file_sha256(stage / INDEX), 'derived_sha256': file_sha256(stage / PATCH),
                 'derived_bytes': (stage / PATCH).stat().st_size, 'retained_tensor_count': len(mapping) - len(parts),
                 'method': 'FP32 W + scale × (B @ A), then one cast to BF16; untouched original shards linked',
                 'requires_native_checkpoint_overlay': True, 'generation_cpu_wall_s': perf_counter() - start}
        for name, record in files.items():
            if metadata(stage / name) != record:
                raise ValueError('The shared base changed during overlay staging')
        atomic_json(stage / MANIFEST, proof)
        stage.rename(out)
    verify_overlay(out)
    return proof


def verify_overlay(folder):
    folder = Path(folder).resolve(strict=True)
    proof = read_json(folder / MANIFEST)
    if (proof['status'] != 'COMPLETE' or file_sha256(folder / INDEX) != proof['overlay_index_sha256']
            or file_sha256(folder / PATCH) != proof['derived_sha256']):
        raise ValueError('Modified or incomplete sealed overlay')
    original = Path(proof['inputs']['base'])
    if (file_sha256(original/INDEX) != proof['inputs']['base_index_sha256']
            or any(not (folder/name).is_symlink() or file_sha256(folder/name) != sha
                   for name, sha in proof['auxiliary_source_hashes'].items())):
        raise ValueError('Inherited model config, tokenizer, or original index changed')
    weight_map = read_json(folder / INDEX)['weight_map']
    original_map = read_json(original / INDEX)['weight_map']
    if weight_map.keys() != original_map.keys():
        raise ValueError('Parsed overlay index changed the original key inventory')
    original_targets = {name: p['original_shard'] for name,p in proof['targets'].items()}
    if (any(original_map[name] != shard for name, shard in original_targets.items())
            or any(name != (PATCH if key in original_targets else original_map[key] + '.base')
                   for key, name in weight_map.items())):
        raise ValueError('Overlay changed an undeclared projection')
    headers = {}
    for alias, want in proof['base_files'].items():
        if not (folder/alias).is_symlink() or metadata(folder/alias) != want:
            raise ValueError(f'Original immutable shard changed at {alias}')
        headers[alias] = want['keys']
    headers[PATCH] = metadata(folder / PATCH)['keys']
    return proof, overlay_inventory(weight_map, headers)


@contextmanager
def native_checkpoint_overlay(folder):
    """Pinned vLLM V0 loader context; restore the original loader after model init."""
    from importlib.metadata import version
    from safetensors import safe_open

    when = Path(folder).resolve(strict=True)
    if version('vllm') != '0.8.5.post1':
        raise ValueError('Thin overlay loading is pinned to vLLM 0.8.5.post1')
    if not (when / MANIFEST).is_file():
        raise ValueError('Expected a sealed Turn39 thin overlay, not a regular checkpoint')
    _, plan = verify_overlay(when)
    from vllm.model_executor.model_loader.loader import DefaultModelLoader

    saved = DefaultModelLoader._get_weights_iterator
    hits = 0

    def load(self, source):
        nonlocal hits
        if Path(source.model_or_path).resolve() != when:
            return saved(self, source)
        hits += 1
        if hits != 1 or source.prefix:
            raise ValueError('Expected one primary checkpoint load from the exact thin overlay')
        if self.counter_before_loading_weights == 0.:
            self.counter_before_loading_weights = perf_counter()

        def tensors():
            for filename, names in plan:
                with safe_open(when / filename, framework='pt', device='cpu') as f:
                    for name in names:
                        yield name, f.get_tensor(name)

        return tensors()

    DefaultModelLoader._get_weights_iterator = load
    try:
        yield
        if hits != 1:
            raise ValueError('The pinned native loader did not consume the overlay in this process')
    finally:
        DefaultModelLoader._get_weights_iterator = saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'adapter', 'out'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    parser.add_argument('--depth', required=True, choices=('last2','last4','full'))
    parser.add_argument('--scale', type=float, default=1.)
    args = parser.parse_args()
    state = staged_overlay(args.base, args.adapter, args.out, args.depth, args.scale)
    print(json.dumps({'status': state['status'], 'targets': len(state['targets']), 'layers': state['inputs']['layers'],
                      'derived_bytes': state['derived_bytes'], 'archive_sha256': state['derived_sha256'],
                      'overlay_manifest_sha256': file_sha256(args.out/MANIFEST)}))


if __name__ == '__main__':
    main()
