"""Compare adaptive and fixed prefixes on the same rankings, after prediction."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate_method import load_ranking_file, load_reference
from .pools import KEYS


def diagnose(tp, observed, positives, k):
    """Classify a query using every prefix, including ungraded rows in K."""
    if not positives:
        return "no_known_match"
    passing = 2 * tp > np.maximum(observed, positives)
    if not passing.any():
        return "unattainable"
    if k and passing[k - 1]:
        return "passes"
    indices = np.flatnonzero(passing) + 1
    if k < indices[0]:
        return "too_short"
    if k > indices[-1]:
        return "too_long"
    return "between_windows"


def audit(ranking, judgments):
    rows = ranking.merge(
        judgments[[*KEYS, "grade"]], on=KEYS, how="outer", validate="1:1", indicator=True
    )
    if not rows._merge.eq("both").all() or rows.empty:
        raise ValueError("Use precisely the same candidate pool for each method")
    sizes = rows.groupby("query_id").size()
    limits = np.arange(1, sizes.max() + 1)
    totals = np.zeros((4, len(limits)), dtype=np.int64)
    chosen = np.zeros(3, dtype=np.int64)
    positives = 0
    cases = Counter()
    for _, group in rows.sort_values("rank").groupby("query_id"):
        k = int(group.kept.sum())
        ranks = np.arange(1, len(group) + 1)
        if not np.array_equal(ranks, group["rank"]) or not np.array_equal(group.kept, ranks <= k):
            raise ValueError("Expected a complete contiguous ranking and a prefix decision")
        tp = np.cumsum(group.grade.ge(2).fillna(False).to_numpy(dtype=np.int64))
        known = np.cumsum(group.grade.notna().to_numpy(dtype=np.int64))
        pos = int(tp[-1])
        cases[diagnose(tp, known, pos, k)] += 1
        positives += pos
        if k:
            chosen += [k, tp[k - 1], known[k - 1]]
        n = np.minimum(limits, len(group))
        hits, judged = tp[n - 1], known[n - 1]
        totals += np.array([n, hits, judged, 2 * hits > np.maximum(judged, pos)])
    count, hits, judged, passes = totals
    curve = pd.DataFrame(dict(k=limits, returned=count, matches=hits, known=judged, passes=passes))
    curve["precision"] = curve.matches / curve.known
    curve["recall"] = curve.matches / positives
    curve["f1"] = 2 * curve.matches / (curve.known + positives)
    summary = dict(
        queries=len(sizes),
        positives=positives,
        returned=int(chosen[0]),
        matches=int(chosen[1]),
        known=int(chosen[2]),
        queries_by_outcome=dict(cases),
        fixed_limits_passing=int(((curve.precision > 0.5) & (curve.recall > 0.5)).sum()),
        most_queries_passing_fixed=int(curve.passes.max()),
        closest_total_k=int(curve.k.iloc[np.argmin(np.abs(count - chosen[0]))]),
        best_fixed_f1_k=int(curve.k.iloc[curve.f1.argmax()]) if positives else None,
    )
    return curve, summary


def run(reference, ranking, out):
    judgments, _, _ = load_reference(reference)
    [(_, ranks, _)] = list(load_ranking_file(ranking))
    curve, summary = audit(ranks, judgments)
    out.mkdir(parents=True, exist_ok=True)
    curve.to_csv(out / "fixed_limits.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--ranking", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.reference, args.ranking, args.out)
