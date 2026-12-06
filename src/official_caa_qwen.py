"""Frozen MATH development adapter for the official CAA vector and block paths."""

import argparse
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from formal_discovery import atomic_json, digest, read_json
from math_pilot_data import grade

CAA_COMMIT = "5dabbbd9a0bca5f25e174501e959de378806aa48"


def assert_source(checkout):
    head = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(checkout), "status", "--porcelain", "--untracked-files=no"],
                                    text=True).strip()
    if head != CAA_COMMIT or dirty:
        raise ValueError("Expected the untouched pinned official CAA source")


def qwen_bridge(checkout, model_dir, *, tiny_cpu, layers):
    assert_source(checkout)
    sys.path.insert(0, str(checkout))
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
    from llama_wrapper import BlockOutputWrapper, LlamaWrapper
    import generate_vectors as official

    model_path = str(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    device = "cpu" if tiny_cpu else "cuda"
    if tiny_cpu:
        torch.set_num_threads(2)
        torch.manual_seed(12539)
        config = Qwen2Config(vocab_size=max(len(tokenizer), tokenizer.vocab_size), hidden_size=16,
                             intermediate_size=24, num_hidden_layers=1 + max(layers), num_attention_heads=2,
                             num_key_value_heads=1, bos_token_id=tokenizer.bos_token_id,
                             eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id)
        model = Qwen2ForCausalLM(config)
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("Qwen CAA production mode requires an explicitly assigned GPU")
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, local_files_only=True).to(device)
    model.eval()
    bridge = object.__new__(LlamaWrapper)
    bridge.device = device
    bridge.tokenizer = tokenizer
    bridge.model = model
    bridge.model_name_path = model_path
    bridge.use_chat = True
    bridge.END_STR = torch.tensor(tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False),
                                  device=device)
    # Qwen2 v4.52 decoder/attention return tuples; official intervention block is reused verbatim.
    for layer in layers:
        model.model.layers[layer] = BlockOutputWrapper(model.model.layers[layer], model.lm_head,
                                                        model.model.norm, tokenizer)
    all_layers = model.model.layers
    bridge.reset_all = lambda: [all_layers[layer].reset() for layer in layers]
    bridge.set_from_positions = lambda pos: [setattr(all_layers[layer], "from_position", pos) for layer in layers]
    bridge.set_save_internal_decodings = lambda enabled: [
        setattr(all_layers[layer], "save_internal_decodings", enabled) for layer in layers]

    def prompt_tokens(messages, continuation=""):
        body = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        return torch.tensor([tokenizer.encode(body + continuation.strip(), add_special_tokens=False)])
    return bridge, official, prompt_tokens, torch


def fit_vector(bridge, official, prompt_tokens, pairs, out, layers):
    """Route frozen inputs through the upstream vector training routine unchanged."""
    class ComparisonDataset:
        def __init__(self, *_):
            pass

        def __len__(self):
            return len(pairs)

        def __getitem__(self, idx):
            item = pairs[idx]
            return tuple(prompt_tokens(item["messages"], item[name]) for name in
                         ("answer_matching_behavior", "answer_not_matching_behavior"))

    vector_paths = {layer: out / f"vector_{layer}.pt" for layer in layers}
    patch = {
        "ComparisonDataset": ComparisonDataset,
        "get_ab_data_path": lambda _: str(out / "provided_by_frozen_dataset"),
        "get_vector_dir": lambda _: str(out),
        "get_vector_path": lambda _, layer, __: str(vector_paths[layer]),
    }
    previous = {key: getattr(official, key) for key in patch}
    try:
        for key, value in patch.items():
            setattr(official, key, value)
        official.generate_save_vectors_for_behavior(layers=layers, save_activations=False,
                                                    behavior="frozen_math_l5_dev", model=bridge)
    finally:
        for key, value in previous.items():
            setattr(official, key, value)
    return vector_paths


def evaluate(bridge, prompt_tokens, torch, dev, vector_paths, scale, max_tokens, *, tiny_cpu):
    variants = [("base", None)] + [(f"caa_l{layer}", layer) for layer in vector_paths]
    generate = bridge.model.generate
    generated_tokens = 0

    def record_generation(*args, **kwargs):
        nonlocal generated_tokens
        result = generate(*args, **kwargs)
        generated_tokens = int(result.shape[-1] - kwargs["inputs"].shape[-1])
        return result

    bridge.model.generate = record_generation
    rows = []
    for label, layer in variants:
        start = perf_counter()
        vector = (torch.load(vector_paths[layer], map_location=bridge.device, weights_only=True)
                  if layer is not None else None)
        output = []
        for row in dev:
            tokens = prompt_tokens(row["messages"]).to(bridge.device)
            bridge.reset_all()
            if layer is not None:
                bridge.set_add_activations(layer, scale * vector.to(dtype=bridge.model.dtype))
            # Exercise the upstream generation method and Qwen-compatible instruction boundary.
            text = bridge.generate(tokens, max_new_tokens=max_tokens)
            continuation = text.rsplit("<|im_start|>assistant\n", 1)[-1]
            continuation = continuation.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
            elapsed = perf_counter() - start
            updated = {"source_row_id": row["source_row_id"], "text": continuation,
                       "generated_tokens": generated_tokens, "elapsed_s": elapsed}
            if not tiny_cpu:
                updated.update(grade(continuation, row))
            output.append(updated)
        aggregate = {"variant": label, "question_count": len(output), "wall_seconds": perf_counter() - start,
                     "generated_tokens": sum(row["generated_tokens"] for row in output), "outcomes": output}
        if not tiny_cpu:
            for mode in ("strict", "normalized"):
                aggregate[f"{mode}_correct"] = sum(row[f"{mode}_correct"] for row in output)
        rows.append(aggregate)
    bridge.model.generate = generate
    bridge.reset_all()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkout", "model", "pairs", "dev", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--layers", type=int, nargs="+", default=(14, 27))
    parser.add_argument("--scale", type=float, default=1.)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--pair-limit", type=int)
    parser.add_argument("--dev-limit", type=int)
    parser.add_argument("--tiny-cpu", action="store_true")
    args = parser.parse_args()
    dev = read_json(args.dev)
    pairs = read_json(args.pairs)
    if (set(dev) != {"dev", "provenance"} or len(dev["dev"]) != 64 or
            any(row["level"] != 5 for row in dev["dev"]) or not pairs):
        raise ValueError("Expected frozen MATH L5 support pairs and isolated 64-dev export")
    if args.tiny_cpu and (args.pair_limit is None or args.dev_limit is None or max(args.layers) >= 3):
        parser.error("Bound the tiny CPU smoke with pair-limit/dev-limit and layers 0–2")
    if set(row["source_row_id"] for row in dev["dev"]) & set(pair["source_row_id"] for pair in pairs):
        raise ValueError("CAA train pairs overlap development set")
    if args.out.exists() and (args.out / "summary.json").exists():
        raise ValueError("Refusing to replace a CAA receipt")
    args.out.mkdir(parents=True, exist_ok=True)
    bridge, official, prompt_tokens, torch = qwen_bridge(args.checkout, args.model, tiny_cpu=args.tiny_cpu,
                                                        layers=args.layers)
    start = perf_counter()
    selected = pairs[:args.pair_limit]
    vectors = fit_vector(bridge, official, prompt_tokens, selected, args.out, args.layers)
    fit_s = perf_counter() - start
    rows = evaluate(bridge, prompt_tokens, torch, dev["dev"][:args.dev_limit], vectors, args.scale,
                    args.max_tokens, tiny_cpu=args.tiny_cpu)
    atomic_json(args.out / "summary.json", {
        "status": "COMPLETE", "role": "cpu_operator_smoke" if args.tiny_cpu else "dev_native_official_caa",
        "upstream_commit": CAA_COMMIT, "bridge_sha256": digest(Path(__file__)),
        "support_pairs_sha256": digest(args.pairs), "dev_manifest_sha256": digest(args.dev),
        "fit_pairs": len(selected), "fit_seconds": fit_s, "vectors": {str(k): digest(v) for k, v in vectors.items()},
        "device": bridge.device, "temperature": 0., "scale": args.scale, "results": rows,
    })


if __name__ == "__main__":
    main()
