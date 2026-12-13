"""Build a tiny fake catalogue, run SmartCut, and score the predictions locally."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from smartcut.data import SearchStore
from smartcut.prepare import prepare

from . import audit, predict
from .reproduce import evaluate


def vector(a, b):
    # The two queries are orthogonal unit vectors. The first two product
    # coordinates therefore give their respective cosine similarities.
    return json.dumps([a, b, math.sqrt(1 - a * a - b * b)])


def build(out: Path):
    """Make all inputs for a local pipeline run without downloading data."""
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use an empty output directory for the example")
    out.mkdir(parents=True, exist_ok=True)
    titles = [
        "Black pleated trousers",
        "Navy trousers",
        "Linen trousers",
        "Wide-leg trousers",
        "Black jeans",
        "Skirt",
        "Shirt",
        "Trainers",
        "Jacket",
        "Coat",
        "Belt",
        "Bag",
    ]
    broad = [0.52, 0.50, 0.49, 0.46, 0.43, 0.39, 0.30, 0.28, 0.24, 0.23, 0.16, 0.15]
    narrow = [0.58, 0.34, 0.38, 0.45, 0.49, 0.32, 0.31, 0.26, 0.24, 0.21, 0.18, 0.12]
    joint = [0.48, 0.51, 0.49, 0.33, 0.47, 0.39, 0.31, 0.27, 0.23, 0.21, 0.17, 0.16]
    products = [
        {
            "FIRST_GLOBAL_PARENT": f"item{i}",
            "ID_COLOR": "demo",
            "WEBSITE_NAME": title,
            "MODEL": "example",
            "IMAGE_EMBEDING": vector(broad[i], narrow[i]),
            "MIXED_EMBEDING": vector(joint[i], narrow[i]),
        }
        for i, title in enumerate(titles)
    ]
    queries = [
        {"LANGUAGE": "en", "SEARCH_QUERY": "trousers", "EMBEDDING": "[1,0,0]"},
        {"LANGUAGE": "en", "SEARCH_QUERY": "black pleated trousers", "EMBEDDING": "[0,1,0]"},
    ]
    pd.DataFrame(products).to_csv(out / "catalogue.csv", index=False)
    pd.DataFrame(queries).to_csv(out / "queries.csv", index=False)
    data = out / "processed"
    prepare(out / "catalogue.csv", out / "queries.csv", data)
    store = SearchStore(data)
    ref = out / "reference"
    ref.mkdir()
    metadata, judgments, counts = [], [], []
    grades = [[3, 3, 3, 2, 1, None, 0, 0, 0, 0, 0, 0], [3, 1, 1, 1, 1, None, 0, 0, 0, 0, 0, 0]]
    for i, q in enumerate(store.queries):
        qid = q["id"]
        metadata.append(
            dict(
                query_id=qid,
                position=i + 1,
                query_text=q["text"],
                language="en",
                selection="synthetic",
            )
        )
        counts.append(dict(query_id=qid, cutoff_k=sum((g or 0) >= 2 for g in grades[i])))
        for j, product in enumerate(store.products):
            g = grades[i][j]
            judgments.append(
                dict(
                    query_id=qid,
                    variant_id=product["id"],
                    grade=g,
                    rank=j + 1,
                    judgment_status="judged" if g is not None else "unclear",
                    passes_cutoff=(g or 0) >= 2,
                    scope="candidate",
                )
            )
    pd.DataFrame(judgments).to_parquet(ref / "gemini_judgments.parquet", index=False)
    pd.DataFrame(metadata).to_parquet(ref / "queries.parquet", index=False)
    (ref / "reference-summary.json").write_text(json.dumps(dict(queries=counts)))
    return data, ref


def run(out: Path):
    data, ref = build(out)
    predict.export(predict.from_catalogue(data, ref), out / "predictions")
    ranking = out / "predictions" / "ranking_SmartCut.csv.gz"
    evaluate(ref, [ranking], out / "metrics", "SmartCut", "SmartCut")
    audit.run(ref, ranking, out / "audit")
    print("Synthetic example only. All similarities and grades were invented for this test.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
