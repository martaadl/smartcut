"""Build the compact, private replay files from the original experiment snapshots.

Only calibration decisions and unlabelled ranking inputs are processed here.
Use the separate Gemini evaluation kit to score predictions after export.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .pools import KEYS


def calibration(frames, reviews):
    pool = pd.read_parquet(frames, columns=["dev", "qid", "variant_id", "image"])
    sample = pd.read_csv(reviews, usecols=["dev", "qid", "variant_id", "label"])
    pool["gap"] = pool.groupby("qid").image.transform("max") - pool.image
    cols = ["dev", "qid", "variant_id"]
    if sample.duplicated(["qid", "variant_id"]).any():
        raise ValueError("A product has more than one review in the same query")
    merged = sample.merge(pool, on=cols, how="left", validate="1:1")
    if (
        merged.gap.isna().any()
        or merged.qid.nunique() != 50
        or not merged.groupby("qid").size().eq(36).all()
    ):
        raise ValueError("Expected 36 valid review rows per calibration query")
    return merged


def scores(frames, joint, repairs):
    photo = pd.read_parquet(frames, columns=["qid", "variant_id", "image", "row"]).rename(
        columns={"qid": "query_id"}
    )
    # Two omitted catalogue rows were rescored from their original vectors.
    extra = pd.read_json(repairs, precise_float=True)[photo.columns]
    combined = pd.concat([photo, extra], ignore_index=True)
    ranks = pd.read_csv(joint, usecols=[*KEYS, "rank"]).rename(columns={"rank": "joint_rank"})
    table = combined.merge(ranks, on=KEYS, how="outer", validate="1:1")
    if table.isna().any().any() or len(table) != 244272 or table.query_id.nunique() != 100:
        raise ValueError("Photo and joint snapshots must cover the same 244,272 candidates")
    return table


def add_phrases(table, plan, cosines):
    """Align the cached spaCy inputs by catalogue row and omit query text."""
    entries = pd.read_csv(plan, keep_default_na=False).set_index("qid", verify_integrity=True)
    if set(entries.index) != set(table.query_id):
        raise ValueError("The query plan must cover the entire benchmark")
    for qid, pool in table.sort_values("row").groupby("query_id"):
        entry = entries.loc[qid]
        if not entry.active:
            yield pool.assign(head_index=-1, phrases=[[] for _ in range(len(pool))])
            continue
        names = entry.components.split(" | ")
        head = names.index(entry["head"]) if entry["head"] else -1
        with np.load(cosines / f"{qid}.npz") as cached:
            raw = cached["cosines"]
            if (
                raw.shape != (len(pool), len(names) + 1)
                or not np.array_equal(cached["catalog_rows"], pool.row)
                or not np.array_equal(raw[:, 0], pool.image)
            ):
                raise ValueError(f"Misaligned phrase cache for query {qid}")
        yield pool.assign(head_index=head, phrases=raw[:, 1:].tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("frames", "joint", "repairs", "reviews", "development", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--cosines", required=True, type=Path)
    a = parser.parse_args()
    review = calibration(a.development, a.reviews)
    table = scores(a.frames, a.joint, a.repairs)
    table = pd.concat(add_phrases(table, a.plan, a.cosines), ignore_index=True)
    if set(review.qid) & set(table.query_id):
        raise ValueError("Calibration and benchmark query IDs overlap")
    a.out.mkdir(exist_ok=True, parents=True)
    review[["dev", "gap", "label"]].to_parquet(a.out / "calibration.parquet", index=False)
    table.to_parquet(a.out / "scores.parquet", index=False)


if __name__ == "__main__":
    main()
