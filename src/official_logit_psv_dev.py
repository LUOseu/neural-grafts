"""Use the author Logit-PSV pipeline with only a blind MATH L5 dev split adapter."""

import argparse
from copy import copy
import ctypes
from functools import partial
import importlib.metadata as metadata
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from formal_discovery import atomic_json, digest, read_json
from locked_math_l5_release import checked_release
from official_baseline_inputs import _paired_panels
from official_randopt_dev import score_resolved

PIN = "a5551304090c613223875f67e3498f2062a4980e"
STACK = {"torch": "2.10.0+cu128", "transformers": "4.57.6", "vllm": "0.19.0"}


def installed_stack():
    return {name: metadata.version(name) for name in STACK}


def checkpoint_provenance(author, model):
    folder = Path(model)
    config = folder / "config.json"
    if not config.is_file():
        return author(model)
    # The author API takes an HF ID. Keep its version/git collection without reporting a cache revision for a local file.
    provenance = author(folder.name)
    provenance.update(model_revision=None, local_config_sha256=digest(config))
    index = folder / "model.safetensors.index.json"
    if index.is_file():
        provenance["local_weight_index_sha256"] = digest(index)
    return provenance


def preflight_engine():
    import torch
    from vllm import LLM
    from vllm.engine.arg_utils import EngineArgs
    import vllm._C  # Load the author engine's compiled operators without creating an engine.

    if "worker_extension_cls" not in EngineArgs.__dataclass_fields__ or not hasattr(LLM, "collective_rpc"):
        raise RuntimeError("The pinned vLLM API cannot attach the author's worker extension")
    driver = ctypes.CDLL("libcuda.so.1")
    version = ctypes.c_int()
    if driver.cuDriverGetVersion(ctypes.byref(version)) != 0 or version.value < 12080:
        raise RuntimeError(f"CUDA 12.8 driver compatibility check failed ({version.value})")
    return {"driver_api": version.value, "torch_cuda": torch.version.cuda, "compiled_extension": vllm._C.__file__}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkout", "support", "dev", "model", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--population", type=int, default=8)
    parser.add_argument("--sigmas", default="0.5")
    parser.add_argument("--dev-limit", type=int, default=64)
    parser.add_argument("--selection-limit", type=int, default=120)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--require-author-stack", action="store_true")
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--expected-freeze-sha256")
    args = parser.parse_args()
    revision = subprocess.check_output(["git","-C",str(args.checkout),"rev-parse","HEAD"],text=True).strip()
    status = subprocess.check_output(["git","-C",str(args.checkout),"status","--porcelain","--untracked-files=no"],
                                     text=True).strip()
    if revision != PIN or status:
        raise ValueError("Expected the exact official Logit-PSV checkout")
    stack = installed_stack()
    if args.freeze is not None:
        evaluation, contract = checked_release(args.dev, args.freeze, args.expected_freeze_sha256, "logit_psv",
                                               support=args.support)
        fit = read_json(args.support)
        pair = {"train": fit["support"], "dev": evaluation}
        if (not args.require_author_stack or len(pair["train"]) != 120
                or (args.population, args.selection_limit, args.dev_limit, [float(s) for s in args.sigmas.split(",")],
                    args.max_tokens, stack) != (contract["population"], contract["support_count"],
                    contract["test_count"], contract["sigmas"], contract["max_new_tokens"], contract["runtime"])):
            raise ValueError("Unauthorized locked Logit PSV invocation or runtime")
        scope = "locked_test256"
    else:
        if args.expected_freeze_sha256:
            raise ValueError("Provide the locked freeze and its expected hash together")
        pair = _paired_panels(json.loads(args.support.read_text()), json.loads(args.dev.read_text()), dataset="math500")
        scope = "dev"
    if args.require_author_stack and stack != STACK:
        raise RuntimeError(f"Expected author's pinned runtime. Expected {STACK}, found {stack}")
    if args.require_author_stack:
        if not args.preflight and args.dev_limit != len(pair["dev"]):
            raise ValueError("The queued official run must score the whole frozen development panel")
        # The preflight always examines the complete panel, including when resumed by an older installer.
        args.dev_limit = len(pair["dev"])
    sys.path.insert(0, str(args.checkout))
    from logit_psv import run
    from logit_psv.tasks import MATH500
    run.provenance = partial(checkpoint_provenance, run.provenance)

    class FrozenMATH(MATH500):
        def load(self, split, n=None):
            if split not in ("train", "test"):
                raise ValueError("The official workflow only exposes frozen support and the authorized evaluation")
            rows = pair["train" if split == "train" else "dev"]
            return [{"messages": [{"role": "user", "content": row["problem"] + "\n\n" + self.INSTRUCTION}],
                     "ground_truth": row["ground_truth"]} for row in rows[:n]]
    run.get_task = lambda task, train_samples: FrozenMATH() if task == "math500" else None
    cli = ["--model", str(args.model), "--task", "math500", "--population", str(args.population),
           "--sigmas", args.sigmas, "--top-k","1,2,4", "--gpus", "1",
           "--train-samples", str(args.selection_limit), "--test-samples", str(args.dev_limit),
           "--max-tokens", str(args.max_tokens), "--out", str(args.out)]
    if args.preflight:
        config = run.parse_args(cli)
        from logit_psv.engine import Engine
        task, data = run.load_data(config)
        with TemporaryDirectory(prefix="logit_psv_dev_preflight_") as directory:
            dry = copy(config)
            dry.out = directory
            run.check_config(dry, data, create=True)
            native_config = read_json(Path(directory) / "config.json")
        payload = {"status": "PASS", "source_commit": revision, "author_pipeline": run.__file__,
                   "engine": Engine.__module__, "native_task": task.name, "installed_stack": stack,
                   "support_count": len(data.train_items), "evaluation_count": len(data.test_items),
                   "dev_count": len(data.test_items) if scope == "dev" else None, "panel": scope,
                   "python": sys.version, "invocation": cli, "author_pins_match": stack == STACK,
                   "native_run_provenance": native_config["provenance"]}
        if args.require_author_stack:
            payload["compiled_engine"] = preflight_engine()
        args.out.mkdir(parents=True, exist_ok=True)
        atomic_json(args.out / "preflight.json", payload)
        print(json.dumps(payload, sort_keys=True))
        return
    if sys.version_info < (3, 12):
        raise RuntimeError("Install the author's Python ≥3.12/sequence-engine environment first")
    from logit_psv.engine import Engine
    generate = Engine.generate
    set_member = Engine.set_member
    clear = Engine.clear_member
    load_data = run.load_data
    dev_prompts = None
    args.out.mkdir(parents=True, exist_ok=True)
    raw = args.out / "raw_receipts.jsonl"

    def record_generate(engine, prompts, max_tokens):
        texts = generate(engine, prompts, max_tokens)
        if prompts is dev_prompts:
            row = {"member": getattr(engine, "_observed_member", None), "texts": texts}
            with raw.open("a") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        return texts

    def record_member(engine, seed, sigma):
        result = set_member(engine, seed, sigma)
        engine._observed_member = (seed, sigma)
        return result

    def record_clear(engine):
        result = clear(engine)
        engine._observed_member = None
        return result

    def record_load(config):
        nonlocal dev_prompts
        task, data = load_data(config)
        dev_prompts = data.test_prompts
        return task, data

    Engine.generate = record_generate
    Engine.set_member = record_member
    Engine.clear_member = record_clear
    run.load_data = record_load
    start = perf_counter()
    try:
        run.main(cli)
    finally:
        Engine.generate = generate
        Engine.set_member = set_member
        Engine.clear_member = clear
        run.load_data = load_data
    native_result = args.out / "results.json"
    result = read_json(native_result)
    recorded = {tuple(row["member"]) if row["member"] else None: row["texts"]
                for row in map(json.loads, raw.read_text().splitlines())}
    ballots = [recorded[row["seed"], row["sigma"]] for row in result["selected"]]
    subset = pair["dev"][:args.dev_limit]
    atomic_json(args.out / "summary.json", {
        "status": "COMPLETE", "role": f"{scope}_native_official_logit_psv", "upstream_commit": PIN,
        "locked_freeze_sha256": args.expected_freeze_sha256,
        "input_sha256": {key: digest(getattr(args, key)) for key in ("support", "dev")},
        "bridge_sha256": digest(Path(__file__)), "invocation": cli,
        "installed_stack": stack, "raw_sha256": digest(raw) if raw.exists() else None,
        "wall_seconds": perf_counter() - start, "native_result_sha256": digest(native_result),
        "native_result": result, "normalized": {k: score_resolved(ballots, subset, int(k)) for k in result["accuracy"]},
    })


if __name__ == "__main__":
    main()
