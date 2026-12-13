"""

Usage:
  python -m evaluation.evaluate_method --reference gemini-reference-100-queries.zip --out results \
      [--predictions smartcut_predictions_100_queries.zip --name c3] \
      [--ranking ranking_A.csv.gz --ranking ranking_cos_mixed.csv.gz ...] \
      [--baseline cos_mixed:shown_cos_mixed] [--runtime runtime_ms.csv]

--reference: the reference ZIP file or its extracted folder.
--predictions: a ZIP or folder in the smartcut_predictions_100_queries format (one method).
--ranking: a CSV(.gz) with query_id, variant_id, rank and one or more shown_* columns
  (1 = shown, 0 = cut). Each shown_* column is evaluated as its own method, named
  <file stem without "ranking_">:<column>.
--baseline: a method name; comparison.csv then adds every method's paired difference to it.
--scope: keep only reference rows with this scope (e.g. candidate: the shortlist, without the
  exclusion-audit samples); k_g becomes the number of accepted rows in that scope. Implies --restrict.
--restrict: keep only the (query, product) pairs in the reference and re-rank 1..N in the method's
  order, so every method is judged on the same graded pool (no unknown products outside it).
--prefix: put this in front of the method names of every --ranking file (e.g. old_).
--cutoff-baseline: a method with a cutoff (e.g. A); team_cutoff.csv then adds the paired bootstrap
  95% CI of every method's summed F1 minus this one's.

Outputs (in --out): one folder per method (per_query.csv, summary.csv, pooled.json,
top10_without_grade.csv), comparison.csv (per-query means), comparison_vs_baseline.csv (paired
differences to --baseline with 95% CIs) and team_cutoff.csv (team definition, below).

Team definition (team_cutoff.csv, the numbers we report): TP, FP and FN are summed over all queries
and kept items without a grade (unclear, unjudged, outside the reference) are left out:
  precision = TP / (TP + FP), recall = TP / (TP + FN), F1 = 2 TP / (2 TP + FP + FN).
  perfect_f1 is the best summed F1 any cutoff of the method's ranking could reach (one cutoff per
  query, chosen with Gemini's grades: an upper bound, not a method); f1_cut_at_gemini_count cuts
  every query at Gemini's own count k_g.

Reference: one row per (query_id, variant_id) Gemini saw. Grade 3 strong, 2 valid, 1 near miss,
0 unrelated; grades 2 and 3 are accepted (passes_cutoff), and Gemini's cutoff k_g is the number of accepted items. Pairs Gemini did not see, and unclear or unjudged pairs, are UNKNOWN: they are never
counted as relevant, and the coverage columns show how many there are.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

NDCG_DEPTHS = (10, 50, 100)
BOOTSTRAP = 2000


class Source:
    """A ZIP file or a folder, read by member name."""

    def __init__(self, path):
        self.path = Path(path)
        self.zip = zipfile.ZipFile(self.path) if self.path.suffix.lower() == ".zip" else None

    def open(self, name):
        if self.zip is None:
            return open(self.path / name, "rb")
        matches = [m for m in self.zip.namelist() if m == name or m.endswith("/" + name)]
        if len(matches) != 1:
            raise SystemExit(f"{self.path}: expected one member named {name}, found {matches}")
        return self.zip.open(matches[0])


# ---------------------------------------------------------------------------------------- loading


def load_reference(path):
    ref = Source(path)
    with ref.open("gemini_judgments.parquet") as f:
        judgments = pd.read_parquet(io.BytesIO(f.read()))
    with ref.open("reference-summary.json") as f:
        summary = json.load(f)
    with ref.open("queries.parquet") as f:
        queries = pd.read_parquet(io.BytesIO(f.read()))
    kg = {q["query_id"]: int(q["cutoff_k"]) for q in summary["queries"]}
    accepted = judgments[judgments["passes_cutoff"].eq(True)].groupby("query_id").size()
    if any(accepted.get(q, 0) != k for q, k in kg.items()):
        raise SystemExit("reference cutoff_k does not equal the number of accepted items")
    if set(kg) != set(queries["query_id"]):
        raise SystemExit(
            "reference queries.parquet and reference-summary.json list different queries"
        )
    return judgments, kg, queries


def load_legacy_zip(path, name):
    pred = Source(path)
    with pred.open("queries_100.csv") as f:
        extra = pd.read_csv(f, dtype={"query_id": str})[["query_id", "used_components"]]
    with pred.open("smartcut_predictions_100_queries.csv") as f:
        ranks = pd.read_csv(
            f,
            usecols=["query_id", "variant_id", "rank", "passes_cutoff"],
            dtype={"query_id": str, "variant_id": str, "rank": np.int64},
            engine="pyarrow",
        )
    ranks["kept"] = ranks.pop("passes_cutoff").astype(str).str.lower().eq("true")
    extra["used_components"] = extra["used_components"].astype(str).str.lower().eq("true")
    yield name, ranks, extra


def load_ranking_file(path):
    path = Path(path)
    header = pd.read_csv(path, nrows=0).columns.tolist()
    shown = [c for c in header if c.startswith("shown_")]
    missing = {"query_id", "variant_id", "rank"}.difference(header)
    if missing:
        raise SystemExit(f"{path}: needs query_id, variant_id and rank columns; has {header}")
    data = pd.read_csv(
        path,
        usecols=["query_id", "variant_id", "rank", *shown],
        dtype={"query_id": str, "variant_id": str},
        engine="pyarrow",
    )
    stem = re.sub(r"^ranking_", "", path.name.split(".")[0])
    base = data[["query_id", "variant_id", "rank"]].astype({"rank": np.int64})
    if not shown:  # a ranking without a cutoff: only the ranking metrics apply
        ranks = base.copy()
        ranks["kept"] = False
        ranks.attrs["no_cutoff"] = True
        yield stem, ranks, None
    for col in shown:
        values = set(pd.unique(data[col].astype(str)))
        if not values <= {"0", "1", "True", "False", "true", "false", "1.0", "0.0"}:
            raise SystemExit(f"{path}: {col} has values {sorted(values)[:5]}, expected 0/1")
        ranks = base.copy()
        ranks["kept"] = data[col].astype(str).isin({"1", "True", "true", "1.0"}).to_numpy()
        yield f"{stem}:{col}", ranks, None


def restrict_to_reference(ranks, pairs):
    """Keep the pairs that are in the reference and re-rank 1..N per query in the method's order."""
    attrs = dict(ranks.attrs)
    ranks = ranks.merge(pairs, on=["query_id", "variant_id"], how="inner")
    ranks = ranks.sort_values(["query_id", "rank"], kind="stable")
    ranks["rank"] = ranks.groupby("query_id").cumcount().add(1).astype(np.int64)
    ranks = ranks.reset_index(drop=True)
    ranks.attrs.update(attrs)
    return ranks


def check_ranks(name, ranks, kg, judgments):
    """Validate one method's full ranking; return notes for the run output."""
    notes = []
    if set(ranks["query_id"]) != set(kg):
        raise SystemExit(
            f"{name}: query IDs differ from the reference "
            f"({len(set(ranks['query_id']) - set(kg))} extra, {len(set(kg) - set(ranks['query_id']))} missing)"
        )
    if ranks.duplicated(["query_id", "variant_id"]).any():
        raise SystemExit(f"{name}: duplicate (query_id, variant_id) rows")
    sizes = ranks.groupby("query_id").agg(
        n=("rank", "size"), lo=("rank", "min"), hi=("rank", "max"), distinct=("rank", "nunique")
    )
    if not (
        (sizes["lo"] == 1) & (sizes["hi"] == sizes["n"]) & (sizes["distinct"] == sizes["n"])
    ).all():
        raise SystemExit(f"{name}: ranks are not 1..N without ties for every query")
    notes.append(f"catalog size per query: {sorted(sizes['n'].unique().tolist())}")
    if ranks.attrs.get("no_cutoff"):
        notes.append("no shown_* column: ranking metrics only")
        return notes
    kept = ranks[ranks["kept"]].groupby("query_id")["rank"].agg(["size", "max"])
    prefix = kept["size"].eq(kept["max"])
    if not prefix.all():
        notes.append(
            f"WARNING: in {int((~prefix).sum())} queries the shown set is not the top k_s of the ranking"
        )
    empty = len(kg) - len(kept)
    if empty:
        notes.append(f"{empty} queries show nothing (k_s = 0)")
    lost = (
        judgments.merge(ranks[["query_id", "variant_id"]], how="left", indicator=True)["_merge"]
        .eq("left_only")
        .sum()
    )
    if lost:
        raise SystemExit(f"{name}: {lost} reference pairs are missing from the ranking")
    return notes


# ---------------------------------------------------------------------------------------- metrics


def dcg(gains):
    gains = np.asarray(gains, dtype=float)
    return float((gains / np.log2(np.arange(2, gains.size + 2))).sum())


def ndcg(order_gains, all_gains, depth):
    ideal = dcg(sorted(all_gains, reverse=True)[:depth])
    return dcg(order_gains[:depth]) / ideal if ideal > 0 else math.nan


def spearman(a, b):
    if len(a) < 3:
        return math.nan
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return math.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def query_metrics(q, ks, kg, rows):
    """rows: every reference row of the query, with the method's rank (`m_rank`) and kept flag (`m_kept`)."""
    known = rows["grade"].notna()
    acc = rows["passes_cutoff"].eq(True)
    in_k = rows["m_kept"]
    hits = int((acc & in_k).sum())
    kept_known = int((known & in_k).sum())
    out = {
        "query_id": q,
        "k_method": ks,
        "k_gemini": kg,
        "size_log2_ratio": math.log2(ks / kg) if kg and ks else math.nan,
        "kept_known": kept_known,
        "kept_coverage": kept_known / ks if ks else math.nan,
        "kept_accepted": hits,
        "precision_judged": hits / kept_known if kept_known else math.nan,
        "precision_lb": hits / ks if ks else math.nan,
    }
    for g in (3, 2, 1, 0):
        out[f"kept_grade{g}"] = int((in_k & rows["grade"].eq(g)).sum())
    out["kept_unknown"] = ks - kept_known
    out["kept_unclear"] = int((in_k & ~known).sum())
    out["kept_outside_reference"] = out["kept_unknown"] - out["kept_unclear"]
    if kg:
        out["recall"] = hits / kg
        out["f1"] = 2 * hits / (ks + kg)
        r = np.sort(rows.loc[acc, "m_rank"].to_numpy())
        f1_curve = 2 * np.arange(1, r.size + 1) / (r + kg)
        best = int(f1_curve.argmax())
        out["f1_best"], out["k_best"] = float(f1_curve[best]), int(r[best])
        out["r_precision"] = int((r <= kg).sum()) / kg
        out["ap"] = float((np.arange(1, r.size + 1) / r).sum() / kg)
        g_rows = rows[acc]
        out["spearman_in_G"] = spearman(g_rows["m_rank"], g_rows["rank"])
    else:
        for name in ("recall", "f1", "f1_best", "k_best", "r_precision", "ap", "spearman_in_G"):
            out[name] = math.nan

    ordered = rows.sort_values("m_rank")
    depth = max(max(NDCG_DEPTHS), kg, 10)
    top = ordered[ordered["m_rank"] <= depth]
    gain = np.zeros(depth)
    gain[top["m_rank"].to_numpy() - 1] = top["grade"].fillna(0).to_numpy()
    all_gains = rows.loc[known, "grade"].to_numpy()
    out["p_at_10"] = int((acc & (rows["m_rank"] <= 10)).sum()) / 10
    out["known_in_top10"] = int((known & (rows["m_rank"] <= 10)).sum())
    for d in NDCG_DEPTHS:
        out[f"ndcg_at_{d}"] = ndcg(gain, all_gains, d)
    out["ndcg_at_kg"] = ndcg(gain, all_gains, kg) if kg else math.nan
    condensed = ordered[ordered["grade"].notna()]
    cg = condensed["grade"].to_numpy()
    out["p_at_10_condensed"] = (
        float(condensed["passes_cutoff"].eq(True).head(10).mean()) if len(condensed) else math.nan
    )
    for d in NDCG_DEPTHS:
        out[f"ndcg_at_{d}_condensed"] = ndcg(cg, all_gains, d)
    return out


def cutoff_curve(rows, kg):
    """For every cutoff of the method's ranking (0 = keep nothing, then after each reference item in
    the method's order): accepted kept (tp), graded kept (clear), and the rank of the last kept item."""
    ordered = rows.sort_values("m_rank")
    zero = np.zeros(1, dtype=np.int64)
    tp = np.concatenate([zero, np.cumsum(ordered["passes_cutoff"].eq(True).to_numpy())])
    clear = np.concatenate([zero, np.cumsum(ordered["grade"].notna().to_numpy())])
    rank = np.concatenate([zero, ordered["m_rank"].to_numpy(dtype=np.int64)])
    return tp, clear, rank, kg


def perfect_cutoff(curves):
    """Best summed F1 = 2 TP / (K_clear + G) over every choice of one cutoff per query (an oracle:
    it uses Gemini's grades). Solved exactly with a Dinkelbach iteration."""
    curves = list(curves)
    G = sum(c[3] for c in curves)
    lam = 0.0
    for _ in range(200):
        picks = [int(np.argmax(2 * tp - lam * clear)) for tp, clear, rank, g in curves]
        TP = sum(int(c[0][i]) for c, i in zip(curves, picks))
        K = sum(int(c[1][i]) for c, i in zip(curves, picks))
        new = 2 * TP / (K + G)
        if abs(new - lam) < 1e-12:
            break
        lam = new
    kept = [int(c[2][i]) for c, i in zip(curves, picks)]
    at_g = [min(c[3], len(c[0]) - 1) for c in curves]  # cut each query at Gemini's own count k_g
    TPg = sum(int(c[0][i]) for c, i in zip(curves, at_g))
    Kg = sum(int(c[1][i]) for c, i in zip(curves, at_g))
    return {
        "perfect_f1": lam,
        "perfect_precision": TP / K if K else math.nan,
        "perfect_recall": TP / G,
        "perfect_median_kept": float(np.median(kept)),
        "f1_cut_at_gemini_count": 2 * TPg / (Kg + G),
    }


def bootstrap_ci(values, seed=0):
    v = np.asarray([x for x in values if not math.isnan(x)])
    if v.size < 2:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, (BOOTSTRAP, v.size))].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


SUMMARY_METRICS = [
    ("cutoff", "precision_judged"),
    ("cutoff", "precision_lb"),
    ("cutoff", "recall"),
    ("cutoff", "f1"),
    ("cutoff", "f1_best"),
    ("cutoff", "size_log2_ratio"),
    ("cutoff", "kept_coverage"),
    ("ranking", "p_at_10"),
    ("ranking", "p_at_10_condensed"),
    ("ranking", "ndcg_at_10"),
    ("ranking", "ndcg_at_10_condensed"),
    ("ranking", "ndcg_at_50"),
    ("ranking", "ndcg_at_100"),
    ("ranking", "ndcg_at_kg"),
    ("ranking", "r_precision"),
    ("ranking", "ap"),
    ("ranking", "spearman_in_G"),
    ("coverage", "known_in_top10"),
]


def summarize(per_query, groups):
    rows = []
    for group_name, mask in groups.items():
        part = per_query[mask]
        for kind, metric in SUMMARY_METRICS:
            v = part[metric].dropna()
            lo, hi = bootstrap_ci(v.to_list())
            rows.append(
                {
                    "group": group_name,
                    "kind": kind,
                    "metric": metric,
                    "queries": len(v),
                    "mean": v.mean(),
                    "ci95_low": lo,
                    "ci95_high": hi,
                    "median": v.median(),
                }
            )
    return pd.DataFrame(rows)


def pooled_counts(per_query):
    if per_query["k_method"].isna().all():
        return {
            "queries": len(per_query),
            "cutoff": None,
            "top10_known_mean": float(per_query["known_in_top10"].mean()),
        }
    sizes = per_query["size_log2_ratio"].dropna()
    return {
        "queries": len(per_query),
        "queries_gemini_k0": int((per_query["k_gemini"] == 0).sum()),
        "queries_method_k0": int((per_query["k_method"] == 0).sum()),
        "kept_total": int(per_query["k_method"].sum()),
        "accepted_total": int(per_query["k_gemini"].sum()),
        "k_method_median": float(per_query["k_method"].median()),
        "k_gemini_median": float(per_query["k_gemini"].median()),
        "kept_by_grade": {
            **{str(g): int(per_query[f"kept_grade{g}"].sum()) for g in (3, 2, 1, 0)},
            "unclear": int(per_query["kept_unclear"].sum()),
            "outside_reference": int(per_query["kept_outside_reference"].sum()),
        },
        "top10_known_mean": float(per_query["known_in_top10"].mean()),
        "pooled_precision_judged": float(
            per_query["kept_accepted"].sum() / max(per_query["kept_known"].sum(), 1)
        ),
        "pooled_recall": float(per_query["kept_accepted"].sum() / per_query["k_gemini"].sum()),
        "pooled_f1": float(
            2
            * per_query["kept_accepted"].sum()
            / (per_query["kept_known"].sum() + per_query["k_gemini"].sum())
        ),
        "method_bigger_2x": int((sizes > 1).sum()),
        "method_smaller_2x": int((sizes < -1).sum()),
        "within_factor_2": int(sizes.abs().le(1).sum()),
        "size_spearman": spearman(per_query["k_method"], per_query["k_gemini"]),
    }


CUTOFF_COLUMNS = [
    "k_method",
    "size_log2_ratio",
    "kept_known",
    "kept_coverage",
    "kept_accepted",
    "precision_judged",
    "precision_lb",
    "kept_grade3",
    "kept_grade2",
    "kept_grade1",
    "kept_grade0",
    "kept_unknown",
    "kept_unclear",
    "kept_outside_reference",
    "recall",
    "f1",
]


def evaluate(name, ranks, extra, judgments, kg, queries, out_root):
    no_cutoff = bool(ranks.attrs.get("no_cutoff"))
    joined = judgments.merge(
        ranks.rename(columns={"rank": "m_rank", "kept": "m_kept"}),
        on=["query_id", "variant_id"],
        how="left",
        validate="one_to_one",
    )
    ks = ranks.groupby("query_id")["kept"].sum().astype(int)
    per_query = pd.DataFrame(
        [
            query_metrics(q, int(ks.get(q, 0)), kg[q], rows)
            for q, rows in joined.groupby("query_id", sort=False)
        ]
    )
    curves = {q: cutoff_curve(rows, kg[q]) for q, rows in joined.groupby("query_id", sort=False)}
    meta = queries.set_index("query_id")[["position", "query_text", "language", "selection"]]
    per_query = meta.join(per_query.set_index("query_id"), how="right").reset_index()
    if extra is not None:
        per_query = per_query.merge(extra, on="query_id", how="left")
    if no_cutoff:
        per_query[CUTOFF_COLUMNS] = math.nan
    per_query.insert(0, "method", name)
    per_query = per_query.sort_values("position")

    groups = {"all": per_query["query_id"].notna()}
    for sel in sorted(per_query["selection"].dropna().unique()):
        groups[f"selection={sel}"] = per_query["selection"].eq(sel)
    if "used_components" in per_query:
        groups["components"] = per_query["used_components"].eq(True)
        groups["fallback"] = per_query["used_components"].eq(False)

    out = out_root / re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
    out.mkdir(parents=True, exist_ok=True)
    per_query.to_csv(out / "per_query.csv", index=False)
    table = summarize(per_query, groups)
    table.insert(0, "method", name)
    table.to_csv(out / "summary.csv", index=False)
    pooled = pooled_counts(per_query)
    (out / "pooled.json").write_text(json.dumps(pooled, indent=2), encoding="utf-8")

    top10 = ranks[ranks["rank"] <= 10].merge(
        judgments[["query_id", "variant_id", "judgment_status"]],
        on=["query_id", "variant_id"],
        how="left",
    )
    gap = top10[top10["judgment_status"].ne("judged")].copy()
    gap["why"] = np.where(
        gap["judgment_status"].isna(), "outside_reference", gap["judgment_status"]
    )
    gap = gap.merge(queries[["query_id", "query_text"]], on="query_id")
    gap[["query_id", "query_text", "variant_id", "rank", "why"]].sort_values(
        ["query_id", "rank"]
    ).to_csv(out / "top10_without_grade.csv", index=False)
    return per_query, pooled, curves


# ------------------------------------------------------------------------------------- comparison

COMPARE_METRICS = [
    "f1",
    "precision_judged",
    "precision_lb",
    "recall",
    "f1_best",
    "size_log2_ratio",
    "p_at_10",
    "p_at_10_condensed",
    "ndcg_at_10",
    "ndcg_at_10_condensed",
    "ndcg_at_100",
    "ndcg_at_kg",
    "r_precision",
    "ap",
    "spearman_in_G",
    "known_in_top10",
]


def find_method(names, wanted):
    """Exact name, or a ranking file's name without its :shown_* column (e.g. A -> A:shown_A_kept)."""
    matches = [n for n in names if n == wanted] or [n for n in names if n.startswith(wanted + ":")]
    if not matches:
        print(f"{wanted} is not among the methods {names}")
        return None
    if len(matches) > 1:
        print(f"{wanted} matches {matches}; using {matches[0]}")
    return matches[0]


def compare(per_query_tables, baseline=None):
    """Mean of each metric per method; with a baseline, the paired mean difference and its 95% CI."""
    data = pd.concat(per_query_tables, ignore_index=True)
    rows = []
    for method, part in data.groupby("method", sort=False):
        k = part["k_method"]
        row = {"method": method, "queries": len(part), "k_median": k.median(), "k_mean": k.mean()}
        for m in COMPARE_METRICS:
            row[m] = part[m].mean()
        rows.append(row)
    means = pd.DataFrame(rows)
    if baseline is None:
        return means, None
    baseline = find_method(data["method"].unique().tolist(), baseline)
    if baseline is None:
        return means, None
    base = data[data["method"] == baseline].set_index("query_id")
    diffs = []
    for method, part in data.groupby("method", sort=False):
        part = part.set_index("query_id")
        for m in COMPARE_METRICS:
            d = (part[m] - base[m].reindex(part.index)).dropna()
            lo, hi = bootstrap_ci(d.to_list())
            diffs.append(
                {
                    "method": method,
                    "metric": m,
                    "queries": len(d),
                    "mean_difference": d.mean(),
                    "ci95_low": lo,
                    "ci95_high": hi,
                    "better": int((d > 0).sum()),
                    "worse": int((d < 0).sum()),
                }
            )
    diffs = pd.DataFrame(diffs)
    diffs.attrs["baseline"] = baseline
    return means, diffs


def write_comparison(out, per_query_tables, baseline):
    means, diffs = compare(per_query_tables, baseline)
    means.to_csv(out / "comparison.csv", index=False)
    print("\nMEANS OVER QUERIES")
    print(means.round(3).to_string(index=False))
    if diffs is not None:
        baseline = diffs.attrs["baseline"]
        diffs.to_csv(out / "comparison_vs_baseline.csv", index=False)
        wide = diffs.pivot(index="method", columns="metric", values="mean_difference")[
            COMPARE_METRICS
        ]
        print(f"\nPAIRED MEAN DIFFERENCE TO {baseline}")
        print(wide.round(3).to_string())


def summed(part, idx):
    """Team definition: TP, FP, FN summed over the queries idx; unclear and ungraded kept items left out."""
    tp = part["kept_accepted"].to_numpy()[idx].sum()
    clear = part["kept_known"].to_numpy()[idx].sum()
    g = part["k_gemini"].to_numpy()[idx].sum()
    return (tp / clear if clear else math.nan), (tp / g if g else math.nan), 2 * tp / (clear + g)


def write_team_table(out, per_query_tables, curves_by_method, cutoff_baseline):
    """team_cutoff.csv: summed precision/recall/F1 per method (team definition), the paired bootstrap
    95% CI of the F1 difference to --cutoff-baseline, and the best summed F1 any cutoff of the
    method's ranking could reach (perfect cutoff)."""
    data = pd.concat(per_query_tables, ignore_index=True)
    names = data["method"].unique().tolist()
    with_cutoff = [n for n in names if not data.loc[data["method"].eq(n), "k_method"].isna().all()]
    base = find_method(with_cutoff, cutoff_baseline) if cutoff_baseline else None
    qids = data.loc[data["method"].eq(base or names[0]), "query_id"].to_numpy()
    tables = {n: data[data["method"].eq(n)].set_index("query_id").reindex(qids) for n in names}
    boots = np.random.default_rng(0).integers(0, len(qids), (BOOTSTRAP, len(qids)))
    everything = np.arange(len(qids))
    base_f1 = np.array([summed(tables[base], b)[2] for b in boots]) if base else None
    rows = []
    for n in names:
        t = tables[n]
        row = {"method": n}
        if n in with_cutoff:
            tp, clear, g = (
                int(t["kept_accepted"].sum()),
                int(t["kept_known"].sum()),
                int(t["k_gemini"].sum()),
            )
            p, r, f = summed(t, everything)
            row.update(
                {
                    "precision": p,
                    "recall": r,
                    "f1": f,
                    "TP": tp,
                    "FP": clear - tp,
                    "FN": g - tp,
                    "kept_unclear_or_ungraded": int(t["kept_unknown"].sum()),
                    "median_kept": t["k_method"].median(),
                }
            )
            if base:
                diff = np.array([summed(t, b)[2] for b in boots]) - base_f1
                lo, hi = np.quantile(diff, [0.025, 0.975])
                row.update(
                    {
                        "f1_minus_baseline": f - summed(tables[base], everything)[2],
                        "ci95_low": lo,
                        "ci95_high": hi,
                        "significant": bool(lo > 0 or hi < 0) if n != base else False,
                    }
                )
        if n in curves_by_method:
            row.update(perfect_cutoff(curves_by_method[n][q] for q in qids))
        rows.append(row)
    table = pd.DataFrame(rows)
    if "f1" in table:
        table = table.sort_values("f1", ascending=False, na_position="last")
    table.to_csv(out / "team_cutoff.csv", index=False)
    print(
        "\nCUTOFF, TEAM DEFINITION (TP/FP/FN summed over queries, unclear left out)"
        + (f"; CI of the F1 difference to {base}" if base else "")
    )
    print(table.round(3).to_string(index=False))


def summarize_runtime(path, out):
    runtime = pd.read_csv(path)
    numeric = runtime.select_dtypes("number")
    table = numeric.describe(percentiles=[0.5, 0.9, 0.95]).T
    table.to_csv(out / "runtime_summary.csv")
    print("\nRUNTIME (ms) per column of", Path(path).name, "; columns:", runtime.columns.tolist())
    print(table.round(1).to_string())


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--reference", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--predictions", help="ZIP or folder in the smartcut_predictions_100_queries format"
    )
    parser.add_argument("--name", default="c3", help="method name for --predictions")
    parser.add_argument(
        "--ranking", action="append", default=[], help="ranking CSV(.gz) with shown_* columns"
    )
    parser.add_argument("--baseline", help="method name to compare every method against")
    parser.add_argument(
        "--include",
        action="append",
        default=[],
        help="an earlier per_query.csv to add to the comparison (no re-evaluation)",
    )
    parser.add_argument("--runtime", help="runtime_ms.csv to summarize")
    parser.add_argument("--scope", help="keep only reference rows with this scope, e.g. candidate")
    parser.add_argument(
        "--restrict",
        action="store_true",
        help="rank every method only within the reference's (query, product) pairs",
    )
    parser.add_argument(
        "--prefix", default="", help="prefix for the method names of --ranking files"
    )
    parser.add_argument(
        "--cutoff-baseline",
        help="method with a cutoff to compare the summed (team-definition) F1 against, e.g. A",
    )
    args = parser.parse_args()
    if not (args.predictions or args.ranking or args.include):
        parser.error("give --predictions, --ranking or --include")

    judgments, kg, queries = load_reference(args.reference)
    if args.scope:
        if args.scope not in set(judgments["scope"]):
            raise SystemExit(f"scope {args.scope} not in {sorted(set(judgments['scope']))}")
        judgments = judgments[judgments["scope"].eq(args.scope)].reset_index(drop=True)
        accepted = judgments[judgments["passes_cutoff"].eq(True)].groupby("query_id").size()
        present = set(judgments["query_id"])
        dropped = sorted(set(kg) - present)
        kg = {q: int(accepted.get(q, 0)) for q in kg if q in present}
        print(
            f"scope {args.scope}: {len(judgments)} reference rows, {sum(kg.values())} accepted, "
            f"{len(kg)} queries ({len(dropped)} without rows in this scope dropped: {dropped})"
        )
    restrict = args.restrict or bool(args.scope)
    pairs = judgments[["query_id", "variant_id"]]
    args.out.mkdir(parents=True, exist_ok=True)
    sources = []
    if args.predictions:
        sources.append(lambda: load_legacy_zip(args.predictions, args.name))
    for path in args.ranking:
        sources.append(
            lambda path=path: ((args.prefix + n, r, e) for n, r, e in load_ranking_file(path))
        )

    tables = [pd.read_csv(p, dtype={"query_id": str}) for p in args.include]
    curves = {}
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    for source in sources:
        for name, ranks, extra in source():
            if restrict:
                before = len(ranks)
                ranks = restrict_to_reference(ranks, pairs)
                print(f"{name}: restricted to the reference pool, {before} -> {len(ranks)} rows")
            for note in check_ranks(name, ranks, kg, judgments):
                print(f"{name}: {note}")
            per_query, pooled, curves[name] = evaluate(
                name, ranks, extra, judgments, kg, queries, args.out
            )
            tables.append(per_query)
            size = (
                f"k_s median {pooled['k_method_median']:.0f} (Gemini {pooled['k_gemini_median']:.0f})"
                if "k_method_median" in pooled
                else "no cutoff"
            )
            print(
                f"{name}: {size}; "
                f"F1 {per_query['f1'].mean():.3f}; P@10 {per_query['p_at_10'].mean():.3f}; "
                f"nDCG@10 {per_query['ndcg_at_10'].mean():.3f}; graded in top 10 {pooled['top10_known_mean']:.1f}",
                flush=True,
            )
            del ranks
    write_comparison(args.out, tables, args.baseline)
    write_team_table(args.out, tables, curves, args.cutoff_baseline)
    if args.runtime:
        summarize_runtime(args.runtime, args.out)


if __name__ == "__main__":
    main()
