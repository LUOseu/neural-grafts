"""Generate blind support/dev data files for author-pinned external baselines."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from formal_discovery import atomic_json, digest, read_json
from math_pilot_data import problem_key

RESOLVED = {"value", "symbolic", "structured"}


def _panel(data, name, count, *, dataset):
    if set(data) != {name, "provenance"}:
        raise ValueError(f"Expected an isolated {name} export with provenance")
    rows = data[name]
    if len(rows) != count or len({row["source_row_id"] for row in rows}) != count:
        raise ValueError(f"Expected {count} unique {name} questions")
    if dataset == "math500" and any(row["level"] != 5 for row in rows):
        raise ValueError("Only the frozen Level-5 MATH scope may be exported")
    return rows


def _issue_ids(rows, dataset):
    if dataset == "math500":
        return {problem_key(row["problem"]) for row in rows}
    return {(tuple(sorted(row["numbers"])), row["target"]) for row in rows}


def _paired_panels(support, dev, *, dataset):
    fit = _panel(support, "support", 120, dataset=dataset)
    check = _panel(dev, "dev", 64, dataset=dataset)
    if support["provenance"]["parent_formal_split_sha256"] != dev["provenance"]["parent_formal_split_sha256"]:
        raise ValueError("Support and dev exports belong to different studies")
    if _issue_ids(fit, dataset) & _issue_ids(check, dataset):
        raise ValueError("Support and dev questions overlap")
    return {"train": fit, "dev": check}


def _write_immutable(path, content):
    encoded = content.encode()
    if path.exists() and path.read_bytes() != encoded:
        raise ValueError(f"Refusing to replace a changed frozen input {path}")
    if not path.exists():
        path.write_bytes(encoded)


def export_randopt(support, dev, out, *, dataset="math500"):
    """Write separate train/dev inputs. Official CLI calls its scoring split 'test'."""
    panels = _paired_panels(support, dev, dataset=dataset)
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, rows in panels.items():
        if dataset == "math500":
            path = out / f"{name}.jsonl"
            lines = (json.dumps({"problem": row["problem"], "answer": row["ground_truth"],
                                 "level": row["level"], "subject": row["subject"]},
                                ensure_ascii=False) for row in rows)
            content = "\n".join(lines) + "\n"
        elif dataset == "countdown":
            path = out / f"{name}.json"
            content = json.dumps([{k: row[k] for k in ("numbers", "target")} for row in rows]) + "\n"
        else:
            raise ValueError(f"Unsupported protocol {dataset}")
        _write_immutable(path, content)
        paths[name] = path
    return paths


def support_receipts(run, support_manifest):
    summary = read_json(run / "summary.json")
    contract_path = run / "contract.json"
    contract = read_json(contract_path)
    if (summary["status"] != "COMPLETE" or summary["contract_sha256"] != digest(contract_path)
            or contract["split_sha256"] != digest(support_manifest)
            or contract["panel"] != "support" or contract["questions"] != 120 or contract["draws"] != 8):
        raise ValueError("Support archive scope or integrity mismatch")
    rows = []
    for batch, hashes in sorted(summary["covered_file_hashes"].items()):
        file = run / "ballots" / f"{batch}.json"
        if digest(file) != hashes["ballots_sha256"]:
            raise ValueError(f"Corrupt or modified support ballot {file}")
        rows.extend(read_json(file)["rows"])
    if len(rows) != 960 or {(row["q"], row["member"]) for row in rows} != {
            (q, m) for q in range(120) for m in range(8)}:
        raise ValueError("Incomplete or duplicate frozen support ballot")
    return rows


def validate_mixed_pairs(questions, rows):
    outcomes = defaultdict(dict)
    for row in sorted(rows, key=lambda row: (row["q"], row["member"])):
        result = row["outcomes"]["2048"]
        if (result["normalized_kind"] in RESOLVED and result["gold_kind"] in RESOLVED
                and row["text"].strip()):
            outcomes[row["q"]].setdefault(result["normalized_correct"], row)
    pairs = []
    for q, sides in sorted(outcomes.items()):
        if set(sides) != {False, True}:
            continue
        pos, neg = sides[True], sides[False]
        pairs.append({
            "question": questions[q]["messages"][-1]["content"],
            "messages": questions[q]["messages"],
            "answer_matching_behavior": pos["text"],
            "answer_not_matching_behavior": neg["text"],
            "source_row_id": questions[q]["source_row_id"],
            "members": [pos["member"], neg["member"]],
        })
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("support", "dev", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--support-run", type=Path)
    parser.add_argument("--dataset", choices=("math500", "countdown"), default="math500")
    args = parser.parse_args()
    support, dev = read_json(args.support), read_json(args.dev)
    paths = export_randopt(support, dev, args.out, dataset=args.dataset)
    counts = {key: len(support["support"] if key == "train" else dev["dev"]) for key in paths}
    parents = {name: digest(getattr(args, name)) for name in ("support", "dev")}
    if args.support_run is not None:
        if args.dataset != "math500":
            raise ValueError("This support receipt adapter is pinned to MATH L5")
        pairs = validate_mixed_pairs(support["support"], support_receipts(args.support_run, args.support))
        path = args.out / "caa_pairs.json"
        _write_immutable(path, json.dumps(pairs, ensure_ascii=False, separators=(",", ":")) + "\n")
        paths["caa_pairs"] = path
        counts["caa_pairs"] = len(pairs)
        parents["support_rollout_summary"] = digest(args.support_run / "summary.json")
    atomic_json(args.out / "input_manifest.json", {
        "scope": "Frozen support and development only",
        "dataset_cli": args.dataset, "counts": counts, "parents": parents,
        "exporter_sha256": digest(Path(__file__)),
        "output": {name: {"path": path.name, "sha256": digest(path)} for name, path in paths.items()},
    })
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
