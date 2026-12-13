"""Write aggregate results without exporting individual queries or product IDs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

METHODS = {
    "SmartCut:shown_selected": "SmartCut (60/40)",
    "A:shown_A_kept": "Joint clusters",
    "A:shown_A_kept_colour": "Joint clusters + colour",
    "A_image:shown_A_image_kept": "Photo clusters",
    "A_image:shown_A_image_kept_colour": "Photo clusters + colour",
    "C:shown_C_kept": "Family clusters",
    "D_mixed:shown_D_mixed_loose": "Joint attributes, loose",
    "D_mixed:shown_D_mixed_strict": "Joint attributes, strict",
    "D_image:shown_D_image_loose": "Photo attributes, loose",
    "D_image:shown_D_image_strict": "Photo attributes, strict",
    "E:shown_E_kept": "Category clusters",
    "Photo:shown_selected": "Photo ranking",
    "Joint:shown_selected": "Joint ranking",
    "Blend70:shown_selected": "70/30 weighting",
    "spaCy:shown_selected": "60/40 with spaCy components",
    "F1Margin:shown_selected": "60/40 with the narrower F1 margin",
    "cos_mixed": "Joint cosine",
    "cos_image": "Photo cosine",
    "cos_fused": "Sum of standardised cosines",
}


def selection_table(directory):
    table = pd.read_csv(directory / "team_cutoff.csv").set_index("method").dropna(subset=["TP"])
    yield "| Method | Median K | Precision | Recall | F1 | Pass |"
    yield "|:---|---:|---:|---:|---:|---:|"
    for name, label in METHODS.items():
        if name not in table.index:
            continue
        row = table.loc[name]
        queries = pd.read_csv(directory / name.replace(":", "_") / "per_query.csv")
        passed = ((queries.precision_judged > 0.5) & (queries.recall > 0.5)).sum()
        yield (
            f"| {label} | {row.median_kept:,g} | {row.precision:.2%} | {row.recall:.2%} | "
            f"{row.f1:.2%} | {passed} |"
        )


def report(root):
    summary = json.loads((root / "audit" / "summary.json").read_text())
    yield "# Benchmark results"
    yield ""
    yield (
        f"The tables use the same {summary['queries']} candidate pools. Precision, recall and F1 "
        "pool counts across queries. Pass counts the queries where both precision and recall "
        "exceeded 50%. Length includes ungraded products. Precision and recall exclude them."
    )
    yield ""
    yield "## Result selection"
    yield ""
    yield from selection_table(root / "comparison")
    yield ""
    yield (
        "The colour and attribute filters can skip products in the ranking. SmartCut always "
        "returns a contiguous prefix. See [the methods](methods.md) for the selection rules."
    )
    yield ""
    yield "## Ablations"
    yield ""
    yield ("All rows use the same length per query except the last, which changes only the margin.")
    yield ""
    yield from selection_table(root / "ablations")
    yield ""
    yield "## Top ten before applying any cutoff"
    yield ""
    yield (
        "Each query carries equal weight. P@10 counts matches in the first ten positions. "
        "nDCG@10 gives more weight to high grades near the top. Both give ungraded items zero credit."
    )
    yield ""
    yield "| Ranking | P@10 | nDCG@10 |"
    yield "|:---|---:|---:|"
    rows = pd.read_csv(root / "comparison" / "comparison.csv").set_index("method")
    seen = set()
    for name, label in METHODS.items():
        key = name.split(":")[0]
        if name not in rows.index or key in seen:
            continue
        seen.add(key)
        row = rows.loc[name]
        yield f"| {label.split(',')[0]} | {row.p_at_10:.2%} | {row.ndcg_at_10:.2%} |"
    yield ""
    yield "## Fixed lengths on the SmartCut ranking"
    yield ""
    yield (
        "Each fixed length is capped at the number of candidates. The three rows use the "
        "median SmartCut length, the closest total number returned and the best fixed F1 "
        "in hindsight, respectively."
    )
    yield ""
    yield "| K | Returned | Matches | Precision | Recall | F1 | Pass |"
    yield "|---:|---:|---:|---:|---:|---:|---:|"
    fixed = pd.read_csv(root / "audit" / "fixed_limits.csv").set_index("k")
    median = (
        pd.read_csv(root / "comparison" / "team_cutoff.csv")
        .set_index("method")
        .at["SmartCut:shown_selected", "median_kept"]
    )
    for k in [int(median), summary["closest_total_k"], summary["best_fixed_f1_k"]]:
        row = fixed.loc[k]
        yield (
            f"| {k} | {row.returned:,.0f} | {row.matches:,.0f} | {row.precision:.2%} | "
            f"{row.recall:.2%} | {row.f1:.2%} | {row.passes:.0f} |"
        )
    yield ""
    yield (
        "[Reproduce these tables](reproduction.md) with the private benchmark bundle. "
        "The benchmark informed model selection, so these results describe this sample."
    )


def write(root, destination):
    destination.write_text("\n".join(report(root)) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write(args.run, args.out)
