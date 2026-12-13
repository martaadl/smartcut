"""Replay the report tables from the private benchmark bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from smartcut import MARGIN

from . import audit, calibrate, predict, report

BASELINES = ("A", "C", "cos_mixed", "A_image", "D_image", "D_mixed", "E", "cos_image", "cos_fused")
ABLATIONS = ("SmartCut", "Photo", "Joint", "spaCy", "F1Margin", "Blend70")


def evaluate(reference, files, out, baseline, cutoff_baseline):
    cmd = [
        sys.executable,
        "-m",
        "evaluation.evaluate_method",
        "--reference",
        str(reference),
        "--restrict",
        "--baseline",
        baseline,
        "--cutoff-baseline",
        cutoff_baseline,
        "--out",
        str(out),
    ]
    for file in files:
        cmd.extend(["--ranking", str(file)])
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    base, out = args.inputs, args.out
    table = base / "scores.parquet"
    ref = base / "gemini-reference-100-queries.zip"
    team = [base / "team" / f"ranking_{name}.csv.gz" for name in BASELINES]
    reviews = base / "calibration.parquet"
    for path in [table, ref, reviews, *team]:
        if not path.is_file():
            parser.error(f"Missing {path}. See docs/reproduction.md for input formats.")
    if out.exists() and any(out.iterdir()):
        parser.error("Use a new output directory to keep previous runs separate")
    out.mkdir(parents=True, exist_ok=True)
    fits = calibrate.calibrate(reviews)
    if fits["F2_50"]["margin"] != MARGIN or fits["F1_50"]["margin"] != predict.F1_MARGIN:
        raise ValueError("The calibration sample disagrees with the frozen parameters")
    (out / "calibration.json").write_text(json.dumps(fits, indent=2) + "\n")
    # Record the predictions before running any code that reads benchmark grades.
    pred = out / "predictions"
    predict.export(predict.from_archive(table), pred, ablations=True)
    files = [pred / f"ranking_{name}.csv.gz" for name in ABLATIONS]
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (out / "predictions.json").write_text(json.dumps(hashes, indent=2) + "\n")
    evaluate(ref, [*team[:3], files[0], *team[3:]], out / "comparison", "cos_mixed", "A")
    evaluate(ref, files, out / "ablations", "SmartCut", "SmartCut")
    audit.run(ref, files[0], out / "audit")
    report.write(out, out / "results.md")


if __name__ == "__main__":
    main()
