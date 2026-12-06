"""Exercise upstream CASE and CISC CPU selectors on synthetic fixtures."""

import argparse
from pathlib import Path
import subprocess
import sys

from formal_discovery import atomic_json, digest


def case_smoke(checkout, out):
    import numpy as np

    fixture = out / "synthetic_case"
    fixture.mkdir(exist_ok=True)
    rng = np.random.default_rng(1851)
    for q in range(12):
        correct = np.array([1, 0, 1, 0] if q < 8 else [1, 0, 0, 0])
        hidden = rng.standard_normal((4, 1, 8)) / 8
        hidden[:, 0, 0] += correct * 4
        np.savez(fixture / f"q{q:04}.npz", ans=hidden, correct=correct,
                 choice=np.where(correct, "7", "5"), gold="7", self_certainty=np.arange(4),
                 mean_logp=-np.arange(4), pred_entropy=np.arange(4), gen_len=np.arange(4))
    entry = checkout / "src" / "compare_selectors.py"
    result = subprocess.run([sys.executable, str(entry), "--diagdir", str(fixture), "--layer", "0"],
                            check=True, capture_output=True, text=True)
    if "CASE         in-Q AUC = 1.000" not in result.stdout:
        raise RuntimeError("Official CASE did not recover the planted fixture label")
    (out / "case_stdout.txt").write_text(result.stdout)
    return {"status": "PASS", "fixture_only": True, "upstream_entry_sha256": digest(entry),
            "archive_compatible": False, "why": "Author answer-token extraction differs from current archived features"}


def cisc_smoke(module_root):
    sys.path.insert(0, str(module_root))
    from cisc.src.post_processing.aggregators import majority, majority_with_conf, NormalizationType
    import cisc.src.post_processing.aggregators as upstream

    answers = ["x", "x", "y"]
    plain = majority(answers)
    weighted = majority_with_conf(answers, [.01, .01, .99], NormalizationType.SOFTMAX, .1)
    if plain[0] != "x" or weighted[0] != "y":
        raise RuntimeError("Official CISC did not recover the planted fixture winner")
    return {"status": "PASS", "fixture_only": True, "upstream_entry_sha256": digest(Path(upstream.__file__)),
            "sc_winner": plain[0], "cisc_winner": weighted[0], "archive_compatible": False,
            "why": "Archive lacks the official confidence inputs from the author's elicitation stage"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path)
    parser.add_argument("--cisc-modules", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.case:
        atomic_json(args.out / "case.json", case_smoke(args.case, args.out))
    if args.cisc_modules:
        atomic_json(args.out / "cisc.json", cisc_smoke(args.cisc_modules))


if __name__ == "__main__":
    main()
