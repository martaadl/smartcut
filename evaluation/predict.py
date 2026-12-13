"""Export ranked lists from cached catalogue vectors or archived benchmark scores."""

from __future__ import annotations

import argparse
import csv
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd

from smartcut.data import SearchStore
from smartcut.retrieval import MARGIN, cutoff, fuse, positions

from .components import component_ranks
from .pools import KEYS, groups, read_pairs
from .streams import ranking_file

F1_MARGIN = 0.05593929008131515


def from_catalogue(data, reference):
    store = SearchStore(data)
    for qid, i, rows in groups(store, read_pairs(reference)):
        query = store.query_vectors[i]
        image = (store.vectors["image"] @ query)[rows]
        joint = (store.vectors["mixed"] @ query)[rows]
        ir = positions(np.argsort(-image, kind="stable"))
        yield pd.DataFrame(
            dict(
                query_id=qid,
                variant_id=[store.products[j]["id"] for j in rows],
                image=image,
                joint_rank=positions(np.lexsort((ir, -joint))),
            )
        )


def from_archive(path):
    table = pd.read_parquet(path)
    required = [*KEYS, "image", "joint_rank", "row"]
    if not set(required) <= set(table) or table.empty or table[required].isna().any().any():
        raise ValueError(f"Expected complete archived columns {required}")
    if table.duplicated(KEYS).any() or table.duplicated(["query_id", "row"]).any():
        raise ValueError("Duplicate archived candidate")
    for _, group in table.sort_values("row").groupby("query_id"):
        yield group


def predictions(pool, ablations=False):
    """The ablations change the order or length separately, one factor at a time."""
    image = pool.image.to_numpy()
    joint_rank = pool.joint_rank.to_numpy()
    photo = np.argsort(-image, kind="stable")
    photo_rank = positions(photo)
    order, _ = fuse(photo_rank, joint_rank)
    k = cutoff(image, MARGIN)
    yield "SmartCut", order, k
    if ablations:
        yield "Photo", photo, k
        yield "Joint", np.argsort(joint_rank), k
        yield "Blend70", fuse(photo_rank, joint_rank, 0.70)[0], k
        yield "F1Margin", order, cutoff(image, F1_MARGIN)
        if "phrases" in pool:
            head = int(pool.head_index.iloc[0])
            phrase_rank = component_ranks(image, np.stack(pool.phrases), head)
            yield "spaCy", fuse(phrase_rank, joint_rank)[0], k


def export(pools, out, ablations=False):
    out.mkdir(parents=True, exist_ok=True)
    writers = {}
    n = 0
    with ExitStack() as stack:
        for pool in pools:
            qid = pool.query_id.iloc[0]
            variants = pool.variant_id.to_numpy()
            for name, order, k in predictions(pool, ablations):
                if name not in writers:
                    stream = stack.enter_context(ranking_file(out / f"ranking_{name}.csv.gz"))
                    writers[name] = csv.writer(stream)
                    writers[name].writerow([*KEYS, "rank", "shown_selected"])
                writers[name].writerows(
                    (qid, variants[j], i, int(i <= k)) for i, j in enumerate(order, 1)
                )
            n += len(pool)
    print(f"Exported {n:,} pairs per method to {out} ({', '.join(writers)})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--archive", type=Path, help="Archived scores and ranks, without grades")
    group.add_argument("--data", type=Path, help="Prepared catalogue")
    parser.add_argument("--reference", type=Path, help="Reference ZIP for candidate IDs only")
    parser.add_argument("--ablations", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.reference) != bool(args.data):
        parser.error("--data and --reference must be supplied together")
    pools = (
        from_archive(args.archive) if args.archive else from_catalogue(args.data, args.reference)
    )
    export(pools, args.out, args.ablations)


if __name__ == "__main__":
    main()
