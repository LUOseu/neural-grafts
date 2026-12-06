#!/usr/bin/env python3
"""Read-only census of local model weights, GPU capacity, data and ML Python environments."""

from collections import Counter
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys


def command(*args, timeout=12):
    try:
        p = subprocess.run(args, text=True, capture_output=True, timeout=timeout)
        return {'status': p.returncode, 'stdout': p.stdout.strip(), 'stderr': p.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {'status': None, 'stdout': '', 'stderr': str(exc)}


def model_files(path, names):
    candidates = sorted(n for n in names if re.match(r'^(model|pytorch_model|consolidated)([._-]|$)', n)
                        and n.endswith(('.safetensors', '.bin', '.pth')))
    indexes = sorted(n for n in names if n.endswith(('.safetensors.index.json', '.bin.index.json')))
    required = set()
    for index in indexes:
        value = json.loads((path / index).read_text())
        required.update(value.get('weight_map', {}).values())
    sizes = {}
    for name in sorted(required or candidates):
        try:
            sizes[name] = (path / name).stat().st_size
        except OSError:
            sizes[name] = None
    return sizes, sorted(required.difference(candidates))


def scan_locations(roots):
    seen, candidates, data, environments, errors = set(), [], [], set(), Counter()
    traversed = 0
    ignored = {'.git', 'node_modules', '__pycache__', '.venv', 'site-packages', '.npm', '.rustup', 'pkgs',
               'blobs', '.cache', '.conda', '.cargo', 'lib', 'lib64', 'include', 'share'}

    def onerror(exc):
        errors[str(exc.errno)] += 1

    def accessible(p, predicate):
        try:
            return predicate(p)
        except OSError as exc:
            onerror(exc)
            return False

    for root in roots:
        for current, dirs, files in os.walk(root, onerror=onerror):
            path = Path(current)
            if path in seen:
                dirs[:] = []
                continue
            seen.add(path)
            traversed += 1
            dirs[:] = [name for name in dirs if name not in ignored]
            environment = 'conda-meta' in dirs or 'pyvenv.cfg' in files
            if environment and 'bin' in dirs:
                for name in ('python', 'python3'):
                    py = path / 'bin' / name
                    if accessible(py, Path.is_file):
                        environments.add(str(py))
                        break
                dirs[:] = []
                continue
            for name in files:
                test = str(path / name).lower()
                if ('countdown' in test or 'gsm8k' in test) and name.endswith(('.parquet', '.jsonl', '.json')):
                    if name.lower() in ('train.parquet', 'test.parquet', 'countdown.json') or re.search(
                        r'countdown.*(v\d|train|test)|(train|test).*gsm8k|gsm8k.*(train|test)', name.lower()
                    ):
                        data.append(str(path / name))
            if 'config.json' not in files:
                if re.search(r'(?i)(?:7b|8b|llama.?3.?1)', str(path)):
                    if any(name.endswith(('.gguf', '.safetensors', '.pth')) for name in files):
                        candidates.append({'path': str(path), 'artifact_only': [name for name in files
                                           if name.endswith(('.gguf', '.safetensors', '.pth'))]})
                continue
            try:
                config = json.loads((path / 'config.json').read_text())
                if not isinstance(config, dict) or not ('model_type' in config or 'architectures' in config):
                    continue
                weights, missing = model_files(path, files)
                total = sum(size for size in weights.values() if size is not None)
                marked = bool(re.search(r'(?i)(?:7b|8b|llama.?3.?1)', str(path)))
                if not (marked or 12_000_000_000 <= total <= 20_000_000_000 or
                        (total > 0 and int(config.get('hidden_size', 0)) >= 3500
                         and int(config.get('num_hidden_layers', 0)) >= 24)):
                    continue
                candidates.append({'path': str(path), 'architectures': config.get('architectures'),
                                   'model_type': config.get('model_type'), 'dtype': config.get('torch_dtype', config.get('dtype')),
                                   'hidden_size': config.get('hidden_size'), 'layers': config.get('num_hidden_layers'),
                                   'quantized': bool(config.get('quantization_config')), 'listed_weight_bytes': total,
                                   'weights': weights, 'missing_from_listing': missing,
                                   'has_tokenizer': bool({'tokenizer.json', 'tokenizer.model'} & set(files))})
            except (OSError, ValueError, TypeError, AttributeError):
                errors['parse'] += 1
    default = shutil.which('python3')
    if default:
        environments.add(default)
    snippet = ('import importlib.metadata as m,json,sys; pk={d.metadata.get("Name", "").lower():d.version '
               'for d in m.distributions()}; print(json.dumps({"python": sys.version.split()[0],'
               '**{key:pk.get(key) for key in ("torch","transformers","accelerate","vllm","peft","safetensors")}}))')
    inventory = {}
    expected = ('torch', 'transformers', 'accelerate', 'vllm', 'peft', 'safetensors')
    for executable in sorted(environments):
        if executable == default or str(Path.home()) in executable or '/data1/bks/' in executable:
            versions = command(executable, '-c', snippet, timeout=4)
            if versions['status'] == 0:
                value = json.loads(versions['stdout'])
                if executable == default or value['torch'] or value['vllm']:
                    inventory[executable] = value
            else:
                inventory[executable] = versions
            continue
        # For other readable environments, inspect installed-package names without executing user Python.
        site_root = Path(executable).parents[1] / 'lib'
        try:
            packages = {m.group(1): m.group(2) for p in site_root.glob('python*/site-packages/*.dist-info')
                        if (m := re.match(r'([a-zA-Z0-9_]+?)-(.+)\.dist-info$', p.name)) and m.group(1) in expected}
            if 'torch' in packages or 'vllm' in packages:
                inventory[executable] = {k: packages.get(k) for k in expected} | {'method': 'dist-info filenames'}
        except OSError as exc:
            onerror(exc)
    return {'candidates': candidates, 'data_paths': sorted(set(data)), 'environments': inventory,
            'directories_scanned': traversed, 'scan_errors_by_errno': dict(errors)}


def main():
    explicit = sys.argv[1:]
    proposed = [str(p) for p in Path('/').glob('data*')] + ['/home', '/models', '/mnt', '/srv', '/opt', '/share',
        str(Path.home() / '.cache' / 'huggingface'), str(Path.home() / '.conda'), str(Path.home() / 'models')]
    if os.environ.get('HF_HOME'):
        proposed.append(os.environ['HF_HOME'])
    # User/model roots are read-only. Skip absent paths but report them explicitly.
    paths = [Path(p).absolute() for p in (explicit or proposed)]
    present = list(dict.fromkeys(p for p in paths if p.is_dir()))
    result = {'host': socket.gethostname(), 'observed_at': datetime.now().astimezone().isoformat(),
              'gpu': command('nvidia-smi', '--query-gpu=index,name,memory.total,memory.used,utilization.gpu,uuid',
                             '--format=csv,noheader,nounits'),
              'gpu_list': command('nvidia-smi', '-L'),
              'driver': command('nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'),
              'visible_gpu_env': os.environ.get('CUDA_VISIBLE_DEVICES'),
              'df': command('df', '-h', *[str(p) for p in present]),
              'roots_scanned': [str(p) for p in present], 'roots_absent': [str(p) for p in paths if not p.is_dir()]}
    result.update(scan_locations(present))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
