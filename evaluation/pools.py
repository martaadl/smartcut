"""Read candidate identifiers, without loading relevance grades."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd

KEYS = ["query_id", "variant_id"]


def read_pairs(reference: Path) -> pd.DataFrame:
    return columns(reference, "gemini_judgments.parquet", KEYS)


def columns(reference, name, fields):
    if reference.is_dir():
        return pd.read_parquet(reference / name, columns=fields)
    with zipfile.ZipFile(reference) as archive:
        return pd.read_parquet(io.BytesIO(archive.read(name)), columns=fields)


def groups(store, pairs):
    """Yield query index and sorted catalogue row numbers in each fixed pool."""
    if pairs.empty or pairs.isna().any().any() or pairs.duplicated(KEYS).any():
        raise ValueError("Supply distinct, complete query/product pairs")
    products = {p["id"]: i for i, p in enumerate(store.products)}
    for qid, group in pairs.groupby("query_id"):
        rows = group.variant_id.map(products)
        if qid not in store.query_lookup or rows.isna().any():
            raise ValueError(f"Unknown query or product in pool {qid}")
        yield qid, store.query_lookup[qid], rows.sort_values().to_numpy(dtype=int)
