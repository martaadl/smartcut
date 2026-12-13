"""Recompute the team's clustering and attribute baselines for each candidate pool."""

from __future__ import annotations

import argparse
import csv
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from evaluation.pools import KEYS, columns, groups, read_pairs
from evaluation.streams import ranking_file
from smartcut.data import SearchStore

from .attributes import GATE, LEVELS, parse
from .clustering import cluster_keep, robust_z
from .probes import ATTRS, fit


def standardize(v):
    if not len(v):
        return v
    return (v - v.mean()) / max(v.std(), 1e-9)


def category(probabilities):
    order = np.argsort(-probabilities)
    n = 1 + np.searchsorted(np.cumsum(probabilities[order]), 0.8)
    return order[:n] if n <= 5 else None


def prioritise(order, pool, keep, score):
    """Rank retained items by a new score, preserving cosine order for rejections."""
    yes = pool[keep]
    selected = yes[np.argsort(-score[keep], kind="stable")]
    return np.concatenate([selected, pool[~keep], order[~np.isin(order, pool)]])


def cluster_method(matrix, scores, probe, qi, order, name):
    """A. Remove colour for clustering, then optionally boost the requested colour."""
    top = order[:300]
    keep = cluster_keep(matrix[top], robust_z(scores)[top], probe.directions)
    colour = probe.query_colour[qi].argmax()
    confident = probe.query_colour[qi, colour] >= 0.4
    probability = probe.product_colour[:, colour]
    score = standardize(scores[top])
    if confident:
        score = score + standardize(probability[top])
    ranking = prioritise(order, top, keep, score)
    selected = np.zeros(len(matrix), bool)
    selected[top] = keep
    filtered = selected & (probability >= 0.5) if confident else selected.copy()
    return ranking, {name + "_kept": selected, name + "_kept_colour": filtered}


def family_method(matrix, scores, probe, qi, order, family_mask, prob, query_prob):
    """C. Cluster inside likely families, then apply confident attribute boosts."""
    pool = order[family_mask[order]][:3000]
    keep = cluster_keep(matrix[pool], robust_z(scores)[pool], probe.directions)
    score = standardize(scores[pool])
    colour = probe.query_colour[qi].argmax()
    if probe.query_colour[qi, colour] >= 0.4:
        score = score + standardize(probe.product_colour[pool, colour])
    for attr, threshold in (("length", 0.9), ("fit", 0.9), ("material", 0.99)):
        values = list(ATTRS[attr])
        ps = np.array([query_prob[attr, v][qi] for v in values])
        index = ps.argmax()
        if ps[index] >= threshold and ps[index] - np.delete(ps, index).max() >= 0.2:
            other = np.max([prob[attr, v][pool] for v in values if v != values[index]], axis=0)
            score = score + standardize(prob[attr, values[index]][pool] - other)
    selected = np.zeros(len(matrix), bool)
    selected[pool] = keep
    return prioritise(order, pool, keep, score), selected


def levels(requests, classifiers, family_mask, n):
    """D. Calculate the share of satisfied attributes at each priority level."""
    category_words = [v for v in requests[1] if v.startswith("cat:")]
    status = "ok"
    if category_words and not any(v in classifiers for v in category_words):
        status = "not_sold"
    fractions = {}
    required = []
    for level in LEVELS:
        available = [v for v in requests[level] if v in classifiers]
        parts = []
        if level == 1:
            cats = [v for v in available if v.startswith("cat:")]
            if cats:
                parts.append(np.any([classifiers[v] >= GATE for v in cats], axis=0))
            elif status == "ok":
                if family_mask is None:
                    status = "no_category"
                else:
                    parts.append(family_mask)
            available = [v for v in available if v not in cats]
        parts.extend(classifiers[v] >= GATE for v in available)
        if parts:
            required.append(level)
        fractions[level] = np.mean(parts, axis=0) if parts else np.zeros(n)
    return fractions, required, status


def level_order(rows, scores, fractions, first=1):
    keys = [-scores[rows]] + [-fractions[i][rows] for i in range(4, first - 1, -1)]
    return rows[np.lexsort(tuple(keys))]


def rankings(store, qi, rows, requests, probes):
    spaces, family, query_family, prob, query_prob = probes
    q = store.query_vectors[qi]
    mixed_vectors, photos = store.vectors["mixed"], store.vectors["image"]
    joint, image = mixed_vectors @ q, photos @ q
    order = rows[np.argsort(-joint[rows], kind="stable")]
    photo = rows[np.argsort(-image[rows], kind="stable")]
    summed = robust_z(joint) + robust_z(image)
    yield "cos_mixed", order, {}
    yield "cos_image", photo, {}
    yield "cos_fused", rows[np.argsort(-summed[rows], kind="stable")], {}

    mixed = spaces["mixed"]
    a, cuts = cluster_method(mixed_vectors, joint, mixed, qi, order, "A")
    yield "A", a, cuts
    yield ("A_image", *cluster_method(photos, image, spaces["image"], qi, photo, "A_image"))

    families = category(query_family[qi])
    family_mask = None
    if families is None:
        c, kept = a, cuts["A_kept"]
    else:
        family_mask = family[:, families].sum(axis=1) >= 0.5
        c, kept = family_method(
            mixed_vectors, joint, mixed, qi, order, family_mask, prob, query_prob
        )
    yield "C", c, {"C_kept": kept}

    for mode in ("image", "mixed"):
        fractions, required, status = levels(
            requests, spaces[mode].levels, family_mask, len(mixed_vectors)
        )
        if status == "not_sold":
            d = order
            loose = strict = np.zeros(len(mixed_vectors), bool)
        else:
            d = level_order(rows, joint, fractions)
            loose = cuts["A_kept"].copy() if status == "no_category" else fractions[1] == 1
            strict = loose.copy()
            for level in required:
                strict &= fractions[level] == 1
            if not strict[rows].any():
                strict = loose.copy()
        name = "D_" + mode
        yield name, d, {name + "_loose": loose, name + "_strict": strict}
        if mode == "mixed":
            # E. Use D's category, cluster photos, then sort retained rows by levels 2–4.
            if status != "ok":
                yield "E", d, {"E_kept": loose}
                continue
            pool = order[loose[order]][:3000]
            keep = cluster_keep(photos[pool], robust_z(joint)[pool], spaces["image"].directions)
            selected = level_order(pool[keep], joint, fractions, first=2)
            e = np.concatenate([selected, pool[~keep], d[~np.isin(d, pool)]])
            mask = np.zeros(len(mixed_vectors), bool)
            mask[selected] = True
            yield "E", e, {"E_kept": mask}


def export(store, reference, out):
    pools = list(groups(store, read_pairs(reference)))
    text = (
        columns(reference, "queries.parquet", ["query_id", "query_text"])
        .set_index("query_id")
        .query_text
    )
    requests = {i: parse(text[qid])[0] for qid, i, _ in pools}
    probes = fit(store, requests)
    print("Fitted catalogue probes", flush=True)
    ids = np.array([p["id"] for p in store.products])
    out.mkdir(parents=True, exist_ok=True)
    writers = {}
    with ExitStack() as stack:
        for qid, qi, rows in pools:
            for name, order, masks in rankings(store, qi, rows, requests[qi], probes):
                if not np.array_equal(np.sort(order), rows):
                    raise ValueError(f"Invalid ordering for {name}")
                if name not in writers:
                    stream = stack.enter_context(ranking_file(out / f"ranking_{name}.csv.gz"))
                    writers[name] = csv.writer(stream)
                    writers[name].writerow([*KEYS, "rank", *["shown_" + field for field in masks]])
                writers[name].writerows(
                    (qid, ids[j], i, *(int(mask[j]) for mask in masks.values()))
                    for i, j in enumerate(order, 1)
                )
    print(f"Exported {len(pools)} queries to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    export(SearchStore(args.data), args.reference, args.out)
