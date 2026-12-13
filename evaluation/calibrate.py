"""Fit one photo-score margin on standalone calibration examples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def fit(gaps, labels, beta=2):
    """Find the best observed boundary with precision and recall strictly above 0.5.

    The reviewed product is selected here if its own score clears the boundary.
    At retrieval time only the number of such products is used.
    """
    x, y = np.asarray(gaps, float), np.asarray(labels)
    if x.ndim != 1 or x.shape != y.shape or not x.size:
        raise ValueError("Need a non-empty vector of gaps and a label for each")
    if not np.isfinite(x).all() or (x < 0).any() or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected nonnegative, finite gaps and binary labels")
    if beta not in (1, 2) or not np.any(y):
        raise ValueError("Use beta 1 or 2 and at least one positive")
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order].astype(bool)
    ends = np.r_[np.flatnonzero(np.diff(x)), len(x) - 1]
    tp = np.cumsum(y)[ends]
    fp, fn = ends + 1 - tp, y.sum() - tp
    p, r = tp / (tp + fp), tp / y.sum()
    b = beta**2
    score = (1 + b) * tp / ((1 + b) * tp + fp + b * fn)
    valid = np.flatnonzero((tp > fp) & (tp > fn))
    # Break ties by precision, then narrower margin. Mark the fallback explicitly.
    if valid.size:
        j = valid[np.lexsort((-x[ends][valid], p[valid], score[valid]))[-1]]
    else:
        j = np.lexsort((-x[ends], p, score, np.minimum(p, r)))[-1]
    return dict(
        margin=float(x[ends[j]]),
        precision=float(p[j]),
        recall=float(r[j]),
        beta=beta,
        feasible=bool(valid.size),
        examples=len(x),
    )


def calibrate(path: Path):
    frame = pd.read_parquet(path, columns=["dev", "gap", "label"])
    if not frame.label.isin(["yes", "no", "missing", "unclear"]).all():
        raise ValueError("Unknown review label")
    frame = frame[frame.label.isin(["yes", "no"])]
    fits = {}
    for n in (15, 50):
        sample = frame[frame.dev <= n]
        for beta in (1, 2):
            fits[f"F{beta}_{n}"] = fit(sample.gap, sample.label.eq("yes"), beta)
    return fits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reviews", type=Path, help="Calibration parquet with dev, gap, label")
    args = parser.parse_args()
    print(json.dumps(calibrate(args.reviews), indent=2))


if __name__ == "__main__":
    main()
