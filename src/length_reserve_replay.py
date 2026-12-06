#!/usr/bin/env python3
"""Audit stage-local generated lengths and replay equal-pair survivor reserves."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


THICKET = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(THICKET / "sh_measured"))
from analyze_scaling_anchors import vote_stop  # noqa: E402

ANCHORS = ("a2_gsm3b_n500", "a3_gsm1b_n5000")
METHODS = ("sh_b", "sh_e")


def load_rows(paths):
    rows = {}
    for path in sorted(paths):
        with path.open() as file:
            for line in file:
                row = json.loads(line)
                index = row["index"]
                if index in rows:
                    raise ValueError(f"Duplicate candidate {index} in {path}")
                rows[index] = row
    if not rows:
        raise ValueError("No candidate rows")
    return rows


def load_stage(method, number, questions, population):
    folder = method / f"stage{number}"
    rows = load_rows(folder.glob("shard[0-9]*.jsonl"))
    exact_fields = {key for row in rows.values() for key in row}
    for index, row in rows.items():
        if (row["q_ids"] != questions or len(row["flags"]) != len(questions)
                or len(row["keys"]) != len(questions) or not set(row["flags"]) <= {0, 1}
                or [row["seed"], row["sigma"]] != population[index]
                or not isinstance(row["tokens"], int) or row["tokens"] <= 0):
            raise ValueError(f"Invalid alignment or token count in {folder}, candidate {index}")
    saved = json.loads((method / f"stage{number}.json").read_text())
    if (len(rows) != saved["n_alive_before"] or len(rows) * len(questions) != saved["evals"]
            or sum(row["tokens"] for row in rows.values()) != saved["tokens"]):
        raise ValueError(f"Stage totals do not reproduce {folder}")
    return rows, sorted(exact_fields)


def rank(ids, scores, lengths=None):
    lengths = np.zeros_like(scores) if lengths is None else lengths
    return ids[np.lexsort((ids, lengths, -scores))]


def correlation(x, y):
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def cutoff_audit(ids, scores, lengths, keep, full_oracle, future_scores, k):
    by_index = rank(ids, scores)
    by_length = rank(ids, scores, lengths)
    baseline, changed = by_index[:keep], by_length[:keep]
    cutoff = np.sort(scores)[-keep]
    tie = scores == cutoff
    tie_ids = ids[tie]
    swaps_in = np.setdiff1d(changed, baseline)
    swaps_out = np.setdiff1d(baseline, changed)
    if not (np.isin(swaps_in, tie_ids).all() and np.isin(swaps_out, tie_ids).all()):
        raise AssertionError("Length changed a strict score decision")
    future_oracle = rank(np.arange(len(future_scores)), future_scores)[:k]
    return {
        "candidates": len(ids), "keep": keep, "cutoff_correct": int(cutoff),
        "candidates_at_cutoff": len(tie_ids),
        "slots_at_cutoff": int(keep - (scores > cutoff).sum()),
        "distinct_length_counts_at_cutoff": int(np.unique(lengths[tie]).size),
        "swaps_in": swaps_in.tolist(), "swaps_out": swaps_out.tolist(),
        "prefix_score_future_score_pearson": correlation(scores, future_scores[ids]),
        "shorter_length_future_score_pearson_within_tie": correlation(-lengths[tie], future_scores[tie_ids]),
        "full_top50_kept_index": int(np.isin(full_oracle, baseline).sum()),
        "full_top50_kept_length": int(np.isin(full_oracle, changed).sum()),
        "future_top50_kept_index": int(np.isin(future_oracle, baseline).sum()),
        "future_top50_kept_length": int(np.isin(future_oracle, changed).sum()),
        "future_mean_accuracy_index_pct": float(future_scores[baseline].mean() * 100),
        "future_mean_accuracy_length_pct": float(future_scores[changed].mean() * 100),
    }


def roster_metrics(ids, panel_flags, panel_keys, test_rows, full_oracle):
    test_ids = [int(index) for index in ids if index in test_rows]
    q = panel_flags.shape[1]
    result = {
        "roster": ids.tolist(),
        "panel_mean_member_accuracy_pct": float(panel_flags[ids].mean() * 100),
        "panel_vote_accuracy_pct": vote_stop(ids, panel_keys, q, panel_flags)[0],
        "full_top50_kept_in_roster": int(np.isin(full_oracle, ids).sum()),
        "official_test_members_cached": len(test_ids),
        "official_test_vote_accuracy_pct": None,
    }
    if len(test_ids) == len(ids):
        keys = {index: test_rows[index]["keys"] for index in test_ids}
        flags = {index: test_rows[index]["flags"] for index in test_ids}
        result["official_test_vote_accuracy_pct"] = vote_stop(ids, keys, len(keys[test_ids[0]]), flags)[0]
    return result


def replay_anchor(anchor):
    discovery = anchor / "discovery"
    ref = json.loads((discovery / "full" / "roster.json").read_text())
    n, q, k = ref["N"], ref["Q"], ref["k"]
    population, order = ref["population"], ref["order"]
    ids = np.arange(n)
    full, full_fields = load_stage(discovery / "full", 0, list(range(q)), population)
    if set(full) != set(ids) or sorted(order) != list(range(q)):
        raise ValueError(f"Incomplete full cache for {anchor}")
    panel_flags = np.array([full[index]["flags"] for index in ids], dtype=np.int16)
    panel_keys = [full[index]["keys"] for index in ids]
    full_scores = panel_flags.sum(axis=1)
    full_oracle = rank(ids, full_scores)[:k]
    if full_oracle.tolist() != [row["index"] for row in ref["roster"]]:
        raise ValueError(f"Full roster mismatch for {anchor}")
    test_rows = load_rows([anchor / "test" / "members.jsonl"])
    test_q_ids = next(iter(test_rows.values()))["q_ids"]
    for index, row in test_rows.items():
        if (row["q_ids"] != test_q_ids or [row["seed"], row["sigma"]] != population[index]
                or len(row["flags"]) != len(test_q_ids) or len(row["keys"]) != len(test_q_ids)):
            raise ValueError(f"Invalid test alignment for {anchor}, candidate {index}")

    methods = {}
    for method in METHODS:
        path = discovery / method
        saved = json.loads((path / "roster.json").read_text())
        if saved["order"] != order or saved["population"] != population:
            raise ValueError(f"Population or question order changed in {path}")
        summaries = saved["stages"]
        first, second, last = (stage["q_cum"] for stage in summaries)
        m1, m2, last_count = (stage["n_alive_after"] for stage in summaries)
        assert q == last and m2 == last_count
        stages = [load_stage(path, i, stage["q_ids"], population)
                  for i, stage in enumerate(summaries)]
        scores = np.zeros(n, dtype=np.int16)
        lengths = np.zeros(n, dtype=np.int64)
        cutoff_results = []
        session_diffs = []
        for i, ((rows, fields), summary) in enumerate(zip(stages, summaries)):
            active = np.array(sorted(rows))
            observed = np.array([rows[index]["flags"] for index in active], dtype=np.int16)
            actual_q = summary["q_ids"]
            scores[active] += observed.sum(axis=1)
            lengths[active] += [rows[index]["tokens"] for index in active]
            ref_flags = panel_flags[np.ix_(active, actual_q)]
            session_diffs.append({"stage": i, "pairs": int(observed.size),
                                  "correctness_disagreements": int((observed != ref_flags).sum()),
                                  "record_fields": fields})
            if i < 2:
                keep = summary["n_alive_after"]
                actual_next = set(stages[i + 1][0])
                if set(rank(active, scores[active])[:keep]) != actual_next:
                    raise ValueError(f"Measured keep set mismatch in {path}/stage{i}")
                future = panel_flags[:, order[summary["q_cum"]:]].mean(axis=1)
                cutoff_results.append(cutoff_audit(active, scores[active], lengths[active], keep,
                                                   full_oracle, future, k))
            elif rank(active, scores[active])[:k].tolist() != [r["index"] for r in saved["roster"]]:
                raise ValueError(f"Measured final roster mismatch in {path}")

        first_rows = stages[0][0]
        first_observed = np.array([first_rows[index]["flags"] for index in ids], dtype=np.int16)
        first_lengths = np.array([first_rows[index]["tokens"] for index in ids])
        first_scores = first_observed.sum(axis=1)
        common_reference = panel_flags.copy()
        common_reference[:, order[:first]] = first_observed
        total_scores = common_reference.sum(axis=1)
        budget = sum(stage["evals"] for stage in summaries)
        middle_earlier = second // 2
        wide = min(m1, (budget - n * first - m1 * (middle_earlier - first)) // (q - middle_earlier))
        future_oracle = rank(ids, panel_flags[:, order[second:]].sum(axis=1))[:k]
        factorial = {}
        for length_tiebreak in (False, True):
            first_kept = rank(ids, first_scores, first_lengths if length_tiebreak else None)[:m1]
            for reserve in (False, True):
                mid, final_keep = (middle_earlier, wide) if reserve else (second, m2)
                stage2_scores = common_reference[np.ix_(first_kept, order[:mid])].sum(axis=1)
                last_kept = rank(first_kept, stage2_scores)[:final_keep]
                roster = rank(last_kept, total_scores[last_kept])[:k]
                pairs = n * first + m1 * (mid - first) + final_keep * (q - mid)
                assert pairs <= budget and final_keep >= k
                label = f"{'length' if length_tiebreak else 'index'}_{'wider' if reserve else 'original'}"
                factorial[label] = {
                    "pairs": int(pairs), "middle_cumulative_questions": mid,
                    "last_stage_pool": int(final_keep), "last_stage_pool_over_k": final_keep / k,
                    "full_top50_kept_at_last_stage": int(np.isin(full_oracle, last_kept).sum()),
                    "future_top50_kept_at_last_stage": int(np.isin(future_oracle, last_kept).sum()),
                    **roster_metrics(roster, panel_flags, panel_keys, test_rows, full_oracle),
                }
        measured_roster = np.array([r["index"] for r in saved["roster"]])
        methods[method] = {
            "stage_pair_caps": [first, second, q], "measured_pair_budget": budget,
            "measured_cutoff_audits": cutoff_results,
            "same_pair_cross_session_replay": factorial,
            "actual_measured_roster_for_reference": roster_metrics(measured_roster, panel_flags, panel_keys,
                                                                   test_rows, full_oracle),
            "cross_session_flag_audit": session_diffs,
            "observed_middle_lengths_available_among_length_first_survivors": int(
                np.isin(rank(ids, first_scores, first_lengths)[:m1], list(stages[1][0])).sum()),
            "pairs_for_two_k_floor_at_unchanged_middle": budget + max(0, 2 * k - m2) * (q - second),
        }
    return {"n": n, "q": q, "k": k, "official_test_questions": len(test_q_ids),
            "official_test_rows": len(test_rows), "full_record_fields": full_fields,
            "full_roster": roster_metrics(full_oracle, panel_flags, panel_keys, test_rows, full_oracle),
            "methods": methods}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchors-root", type=Path, default=THICKET / "runs_sync/sh_measured_anchors_v1")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = {"protocol": {
        "cutoff_audits": "Actual cumulative stage correctness and generated token totals. Stage 2 is conditional on the historically promoted roster.",
        "factorial_replay": "Common actual first-stage predictions; full-session flags for later questions. Length breaks first-stage ties only. Wider arm spends under the original candidate-question pair cap, reaching fewer middle questions.",
        "oracle": "Full and future correctness rankings use a separate full-session cache. Future oracle excludes all questions used in either policy through the middle cutoff. Both are diagnostic scores, not deployment inputs.",
        "test": "Locked test plurality is only returned when all changed roster members have cached test answers.",
        "availability": "No per-question generated lengths; no hypothetical token or GPU-time estimates."},
        "anchors": {anchor: replay_anchor(args.anchors_root / anchor) for anchor in ANCHORS}}
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
