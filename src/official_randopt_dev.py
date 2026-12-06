"""Run untouched author RandOpt on dev data and tag generated texts for common rescoring."""

import argparse
from collections import Counter
from contextlib import contextmanager
import importlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from formal_discovery import atomic_json, digest, read_json
from locked_math_l5_release import checked_release
from math_pilot_data import grade

PIN = "e4c7c29347429ff9e10108065efd285f46611fee"


def ray_gpu_visibility():
    import ray
    return [str(i) for i in ray.get_gpu_ids()], os.environ.get("CUDA_VISIBLE_DEVICES")


def guarded_engine(launch, ray, device, utilization, timings=None, *, probe=None):
    """Budget the author's GPU snapshot and verify the leased card before engine load."""
    signature = inspect.signature(launch)

    def guarded(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        if (ray.cluster_resources().get("GPU") != 1 or
                bound.arguments["num_engines"] != 1 or bound.arguments["tensor_parallel_size"] != 1):
            raise RuntimeError("Native RandOpt dev needs one GPU in its local Ray cluster")
        actual = (probe() if probe else
                  ray.get(ray.remote(num_cpus=0, num_gpus=1)(ray_gpu_visibility).remote(), timeout=90))
        if actual != ([device], device):
            raise RuntimeError(f"Local Ray assigned a GPU outside the leased CUDA device: {actual}")
        start = perf_counter()
        bound.arguments["gpu_memory_utilization"] = utilization
        result = launch(*bound.args, **bound.kwargs)
        if timings is not None:
            timings["launch_and_opt_snapshot"] = perf_counter() - start
        return result
    return guarded


def assert_source(checkout):
    head = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(checkout), "status", "--porcelain", "--untracked-files=no"],
                                    text=True).strip()
    if head != PIN or dirty:
        raise ValueError("Expected the untouched pinned official RandOpt source")


def output_batches(result):
    if isinstance(result, list) and result:
        if getattr(result[0], "outputs", None):
            yield result
        elif isinstance(result[0], list):
            for batch in result:
                if batch and getattr(batch[0], "outputs", None):
                    yield batch


@contextmanager
def register_capture(author, path, timings=None):
    """Pass through Ray outputs unchanged. Observe only author Base and ensemble phases."""
    phase = None
    original_ray = author.ray
    capture_phases = ("evaluate_base_model", "run_ensemble_evaluation")
    names = capture_phases if timings is None else (*capture_phases, "run_sampling")
    originals = {name: getattr(author, name) for name in names}
    counter = Counter()

    class ObserveRay:
        def __getattr__(self, name):
            return getattr(original_ray, name)

        def get(self, *args, **kwargs):
            result = original_ray.get(*args, **kwargs)
            for batch in output_batches(result) if phase in capture_phases else ():
                rank = counter[phase]
                counter[phase] += 1
                for index, request in enumerate(batch):
                    completion = request.outputs[0]
                    row = {"phase": phase, "batch_index": rank, "q": index, "text": completion.text,
                           "generated_tokens": len(completion.token_ids), "finish_reason": completion.finish_reason}
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
            return result

    def scoped(name):
        def observed(*args, **kwargs):
            nonlocal phase
            phase = name
            start = perf_counter()
            try:
                return originals[name](*args, **kwargs)
            finally:
                if timings is not None:
                    timings[name] = perf_counter() - start
                phase = None
        return observed

    with path.open("x") as stream:
        author.ray = ObserveRay()
        for name in originals:
            setattr(author, name, scoped(name))
        try:
            yield
        finally:
            author.ray = original_ray
            for name, implementation in originals.items():
                setattr(author, name, implementation)


def score_resolved(ballots, dev, depth):
    graded = [[grade(text, question) for text, question in zip(batch, dev, strict=True)]
              for batch in ballots[:depth]]
    coverage = wins = 0
    for votes in zip(*graded, strict=True):
        counts = Counter(vote["normalized_key"] for vote in votes if vote["normalized_key"])
        winner = counts.most_common(1)[0][0] if counts else None
        is_correct = {vote["normalized_key"] for vote in votes if vote["normalized_correct"]}
        coverage += bool(is_correct)
        wins += winner in is_correct
    return {"questions": len(dev), "wins": wins, "coverage": coverage, "aggregation_loss_count": coverage - wins}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkout", "inputs", "dev", "model", "out"):
        parser.add_argument(f"--{key}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--population", type=int, default=8)
    parser.add_argument("--dev-limit", type=int, default=64)
    parser.add_argument("--support-limit", type=int, default=120)
    parser.add_argument("--gpu-memory-utilization", type=float)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--expected-freeze-sha256")
    args = parser.parse_args()
    assert_source(args.checkout)
    version_report = {pkg: importlib.metadata.version(pkg) for pkg in ("vllm", "torch", "ray", "transformers")}
    if args.freeze is not None:
        evaluation, contract = checked_release(args.dev, args.freeze, args.expected_freeze_sha256, "randopt")
        inputs = {k: args.inputs / f"randopt_{k}.jsonl" for k in ("train", "test")}
        if ({k: digest(path) for k, path in inputs.items()} != contract["official_input_sha256"]
                or (args.population, args.support_limit, args.dev_limit, args.gpu_memory_utilization, version_report)
                != (contract["population"], contract["support_count"], contract["test_count"],
                    contract["gpu_memory_utilization"], contract["runtime"])):
            raise ValueError("Unauthorized RandOpt parameters, input bytes or runtime")
        scope = "locked_test256"
    else:
        if args.expected_freeze_sha256:
            raise ValueError("Provide the locked freeze and its expected hash together")
        manifest = read_json(args.inputs / "input_manifest.json")
        dev = read_json(args.dev)
        if (manifest["dataset_cli"] != "math500" or set(dev) != {"dev", "provenance"}
                or len(dev["dev"]) != 64 or manifest["parents"]["dev"] != digest(args.dev)):
            raise ValueError("Expected a frozen MATH L5 development-only export")
        for name in ("train", "dev"):
            path = args.inputs / f"{name}.jsonl"
            if manifest["output"][name]["sha256"] != digest(path):
                raise ValueError(f"Modified frozen {name} adapter input")
        evaluation = dev["dev"]
        inputs = {"train": args.inputs / "train.jsonl", "test": args.inputs / "dev.jsonl"}
        scope = "dev"
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not args.preflight and (not device or "," in device):
        raise ValueError("This dev pilot requires one pre-assigned CUDA device")
    sys.path.insert(0, str(args.checkout))
    os.chdir(args.checkout)
    author = importlib.import_module("randopt")
    sys.argv = [str(args.checkout / "randopt.py"), "--dataset", "math500",
                "--train_data_path", str(inputs["train"]),
                "--test_data_path", str(inputs["test"]),
                "--train_samples", str(args.support_limit), "--test_samples", str(args.dev_limit),
                "--model_name", str(args.model), "--population_size", str(args.population),
                "--top_k_ratios", ".125,.25,.5", "--sigma_values", ".0005,.001,.002",
                "--num_engines", "1", "--tp", "1", "--cuda_devices", device,
                "--max_tokens", "2048", "--experiment_dir", str(args.out / "native")]
    native_args = author.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.preflight:
        handler = author.get_dataset_handler(native_args.dataset)
        train, test = author.load_data(handler, native_args)
        if len(train) != args.support_limit or len(test) != args.dev_limit:
            raise ValueError("Native RandOpt loader changed the two separate split sizes")
        for row in test if scope == "dev" else []:
            if not handler.compute_reward(r"\boxed{" + row["ground_truth"] + "}", row["ground_truth"]):
                raise ValueError("Native judge did not accept its target as a rendered candidate")
        atomic_json(args.out / "preflight.json", {"status": "PASS", "commit": PIN, "support": len(train),
                    "evaluation_count": len(test), "panel": scope, "cli": sys.argv,
                    "native_reward_module": handler.reward_module.__file__})
        return
    timings = {}
    if args.gpu_memory_utilization is not None:
        from packaging.version import Version
        import torch
        version = importlib.metadata.version("vllm")
        uuid = os.environ.get("THRIFT_LOCKED_GPU_UUID", "").lower().removeprefix("gpu-")
        if (not device.isdigit() or not uuid or os.environ.get("RAY_ADDRESS") or
                not .1 <= args.gpu_memory_utilization <= .6 or Version(version) < Version("0.10.0")):
            raise RuntimeError("Guarded RandOpt requires a single GPU lease, local Ray and supported vLLM")
        if torch.cuda.device_count() != 1 or str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-") != uuid:
            raise RuntimeError("PyTorch did not resolve the leased GPU UUID")
        author.launch_engines = guarded_engine(author.launch_engines, author.ray, device,
                                               args.gpu_memory_utilization, timings)
    raw = args.out / "raw_receipts.jsonl"
    start = perf_counter()
    try:
        with register_capture(author, raw, timings):
            author.main(native_args)
    finally:
        if args.gpu_memory_utilization is not None and author.ray.is_initialized():
            author.ray.shutdown()
    elapsed = perf_counter() - start
    native_path, = (args.out / "native").glob("*/results.json")
    native = read_json(native_path)
    captured = [json.loads(line) for line in raw.read_text().splitlines()]
    subset = evaluation[:args.dev_limit]
    batches = sorted({row["batch_index"] for row in captured if row["phase"] == "run_ensemble_evaluation"})
    ballots = [[row["text"] for row in captured if row["phase"] == "run_ensemble_evaluation"
                and row["batch_index"] == idx] for idx in batches]
    if len(ballots) != native_args.max_top_k or any(len(batch) != len(subset) for batch in ballots):
        raise ValueError("Incomplete native ensemble receipts")
    atomic_json(args.out / "summary.json", {"status": "COMPLETE", "role": f"{scope}_official_randopt", "commit": PIN,
                "locked_freeze_sha256": args.expected_freeze_sha256,
                "evaluation_manifest_sha256": digest(args.dev),
                "bridge_sha256": digest(Path(__file__)), "raw_sha256": digest(raw), "native_sha256": digest(native_path),
                "wall_seconds": elapsed, "allocated_gpu_h_including_setup": elapsed / 3600,
                "stage_wall_seconds": timings, "native": native,
                "gpu_memory_utilization": args.gpu_memory_utilization,
                "runtime_versions": version_report,
                "normalized": {str(k): score_resolved(ballots, subset, k) for k in native_args.top_k_list}})


if __name__ == "__main__":
    main()
