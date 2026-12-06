#!/usr/bin/env python3
"""Build an isolated copy of the remote formal processors for the focus queue."""

import argparse
import inspect
from pathlib import Path

from formal_discovery import mistral_head_override


def one_replace(text, old, new, path):
    if text.count(old) != 1:
        raise ValueError(f'Unexpected frozen implementation at {path}')
    return text.replace(old, new)


def build(original, target):
    target.mkdir(parents=True,exist_ok=True)
    for name in ('formal_discovery.py','formal_serving.py','weighted_vote_replay.py'):
        source=original/name
        text=source.read_text()
        if name=='formal_discovery.py':
            text=one_replace(text, 'class Runtime:', inspect.getsource(mistral_head_override) + '\n\nclass Runtime:', source)
            text=one_replace(text, "        started = time.perf_counter()\n        self.engine = LLM(",
                "        started = time.perf_counter()\n"
                "        override = mistral_head_override(read_json(Path(contract['model']) / 'config.json'))\n"
                "        self.engine = LLM(", source)
            text=one_replace(text, "            max_num_batched_tokens=contract['max_num_batched_tokens'], disable_log_stats=True,",
                "            max_num_batched_tokens=contract['max_num_batched_tokens'], disable_log_stats=True,\n"
                "            **({'hf_overrides': override} if override else {}),", source)
            text=one_replace(text,
                "    contract = prepare(args)\n    if (directory / 'discovery.json').exists():",
                "    contract = prepare(args)\n    if args.prepare_only:\n        return\n"
                "    if (directory / 'discovery.json').exists():",source)
            text=one_replace(text,
                "    if not args.mock and (len(args.gpus) != 4 or len(set(args.gpus)) != 4):",
                "    if not args.mock and (not 1 <= len(args.gpus) <= 4 or len(set(args.gpus)) != len(args.gpus)):",source)
            text=one_replace(text,
                "Formal discovery requires four distinct GPU indices",
                "Formal discovery requires one to four distinct GPU indices",source)
            text=one_replace(text,
                "    master.add_argument('--mock', action='store_true')",
                "    master.add_argument('--prepare-only', action='store_true')\n"
                "    master.add_argument('--mock', action='store_true')",source)
        if name=='formal_serving.py':
            text=one_replace(text,
                "    if args.calibration_only:\n        return\n    discovery = read_json(args.run_dir / 'discovery.json')",
                """    if args.calibration_only:
        return
    if args.base_pair_only:
        receipts = {}
        for k in (10, 50):
            name = f'base_k{k}_batched'
            path = dest / f'{name}.json'
            if not path.is_file():
                arm = Arm(name,(None,)*k,(1,)*k,tuple(range(k)),calibration[k]['selected_temperature'],0)
                atomic_json(path,evaluate(runtime,'test',arm,args.ingress_batch,stream=2,question_count=len(split['test'])))
            measured = read_json(path)
            receipts[name] = {key: measured[key] for key in
                              ('accuracy_pct','temperature','allocated_one_gpu_s','generated_tokens')}
        atomic_json(dest/'base_focus.json',{'status':'COMPLETE','split_sha256':split_hash,
                                             'completed_arms':list(receipts),'measured':receipts})
        return
    discovery = read_json(args.run_dir / 'discovery.json')""",source)
            text=one_replace(text,
                "    serve.add_argument('--calibration-only', action='store_true')",
                "    serve.add_argument('--calibration-only', action='store_true')\n"
                "    serve.add_argument('--base-pair-only', action='store_true')",source)
        path=target/name
        if path.exists() and path.read_text()!=text:
            raise ValueError(f'Existing focus release changed at {path}')
        path.write_text(text)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original',type=Path)
    parser.add_argument('target',type=Path)
    args=parser.parse_args()
    build(args.original,args.target)
