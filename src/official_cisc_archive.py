"""Run official CISC binary confidence on archived MATH Level 5 dev tickets."""

import argparse
from pathlib import Path
import sys
from time import perf_counter

from formal_discovery import atomic_json, digest, read_json


def archived_tickets(manifest, archive):
    locked = read_json(manifest)
    summary = read_json(archive / "summary.json")
    contract_file = archive / "contract.json"
    contract = read_json(contract_file)
    if (set(locked) != {"dev", "provenance"} or len(locked["dev"]) != 64
            or summary["status"] != "COMPLETE" or summary["contract_sha256"] != digest(contract_file)
            or contract["panel"] != "dev" or contract["stage"] != "shared" or contract["slots"] != 4
            or contract["manifest_sha256"] != digest(manifest)
            or contract["source_row_ids"] != [row["source_row_id"] for row in locked["dev"]]):
        raise ValueError("Expected the 64-dev matched Base4 archive")
    rows = {}
    for filename, expected in summary["receipt_sha256"].items():
        file = archive / "receipts" / filename
        if digest(file) != expected:
            raise ValueError(f"Invalid archive receipt {file}")
        for row in read_json(file)["rows"]:
            rows[row["q"], row["member"]] = row
    if set(rows) != {(q, m) for q in range(64) for m in range(4)}:
        raise ValueError("Incomplete archived candidate pool")
    return locked["dev"], rows


def boxed_span(text, author_math):
    answer = author_math.last_boxed_only_string(text)
    if not answer:
        return None
    start = text.rfind(answer)
    return start, start + len(answer) - 1


def compare_question(question, rows, runner, conf, aggregators, author_math, math_util, confidence_config, softmax):
    prompt = runner.tokenizer.apply_chat_template(question["messages"], add_generation_prompt=True, tokenize=False)
    ballots = []
    for row in rows:
        span = boxed_span(row["text"], math_util)
        if span is not None:
            prefix_count = len(runner.tokenizer.encode(prompt, add_special_tokens=False))
            if prefix_count != row["prompt_tokens"]:
                raise ValueError("Official Runner did not reconstruct the archived original prompt")
        enrichment = conf.generate_confidence(prompt, row["text"], span, runner, confidence_config, None)
        likelihood = None if enrichment is None else enrichment.confidence_likelihoods
        p_true = None if likelihood is None else float(softmax([float(x) for x in likelihood], 1.)[1])
        ballots.append({"normalized_key": row["normalized_key"], "normalized_correct": row["normalized_correct"],
                        "native_answer": author_math.extract_answer_from_last_box(row["text"]),
                        "p_true": p_true})
    report = {"source_row_id": question["source_row_id"], "ballots": ballots}
    for label, field in {"native": "native_answer", "normalized": "normalized_key"}.items():
        answers = [row[field] for row in ballots]
        confidence = [row["p_true"] for row in ballots]
        uniform, _ = aggregators.majority(answers)
        weighted, _ = aggregators.majority_with_conf(answers, confidence, aggregators.NormalizationType.SOFTMAX, .2)
        gold = {author_math.normalize_math(question["ground_truth"])} if label == "native" else {
            row[field] for row in ballots if row["normalized_correct"]}
        report[label] = {"uniform": uniform, "cisc": weighted, "uniform_correct": bool(uniform and uniform in gold),
                         "cisc_correct": bool(weighted and weighted in gold)}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("modules", "model", "manifest", "archive", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--dev-limit", type=int, default=16)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    questions, tickets = archived_tickets(args.manifest, args.archive)
    sys.path.insert(0, str(args.modules))
    from cisc.src import confidence_extraction as conf
    from cisc.src.datasets import math as author_math, math_util
    from cisc.src.post_processing import aggregators
    from cisc.src.post_processing.util import softmax
    from cisc.src.runners import hugging_face_runner
    from transformers import AutoTokenizer

    runner_tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if any(runner_tokenizer.convert_tokens_to_ids(n) in (None, runner_tokenizer.unk_token_id) for n in ("0", "1")):
        raise ValueError("Official CISC likelihood requires single-token binary completions")
    kind = conf.ConfidenceExtractionType
    # generate_confidence compares the disabled option to the Enum member itself.
    config = conf.AggregatedConfidenceExtractionConfig(kind.NONE, kind.BINARY.value, False)
    args.out.mkdir(parents=True, exist_ok=True)
    src = {"confidence": conf, "runner": hugging_face_runner, "aggregator": aggregators}
    report = {"source_sha256": {name: digest(Path(module.__file__)) for name, module in src.items()},
              "archive_sha256": digest(args.archive / "summary.json"), "manifest_sha256": digest(args.manifest),
              "model": str(args.model), "dev_questions": args.dev_limit, "archived_draws": 4,
              "confidence_scheme": "official binary logit confidence, softmax temperature 0.2"}
    if args.preflight:
        atomic_json(args.out / "preflight.json", report | {"status": "PASS", "archived_tickets": len(tickets)})
        return
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Archive scoring requires a pre-assigned CUDA device")
    start = perf_counter()
    runner = hugging_face_runner.Runner(str(args.model), torch_dtype=torch.bfloat16)
    results = [compare_question(q, [tickets[i, m] for m in range(4)], runner, conf, aggregators, author_math,
                                math_util, config, softmax) for i, q in enumerate(questions[:args.dev_limit])]
    totals = {mode: {f"{win}_correct": sum(r[mode][f"{win}_correct"] for r in results)
                     for win in ("uniform", "cisc")} for mode in ("native", "normalized")}
    atomic_json(args.out / "summary.json", report | {"status": "COMPLETE", "results": results, "totals": totals,
                "elapsed_seconds": perf_counter() - start, "answer_regeneration": False})


if __name__ == "__main__":
    main()
