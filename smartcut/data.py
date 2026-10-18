"""Read-only, full-catalog cosine retrieval using memory-mapped vectors."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np


class SearchStore:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        if self.manifest.get("schema_version") != 1:
            raise ValueError("Unsupported prepared-data version")
        self.products = json.loads((self.directory / "products.json").read_text())
        self.queries = json.loads((self.directory / "queries.json").read_text())
        self.dimension = int(self.manifest["dimensions"])
        if len(self.products) != self.manifest["product_count"] or len(self.queries) != self.manifest["query_count"]:
            raise ValueError("Metadata counts do not match the manifest")
        self.query_lookup = {query["id"]: i for i, query in enumerate(self.queries)}
        self.vectors = {mode: self._vectors(f"products_{mode}.f32", len(self.products)) for mode in self.manifest["modes"]}
        self.query_vectors = self._vectors("queries.f32", len(self.queries))
        self.filters = {plural: sorted({p[label] for p in self.products if p.get(label)})
                        for label, plural in (("brand", "brands"), ("section", "sections"), ("family", "families"))}
        self.filter_values = {label: np.array([p.get(label, "") for p in self.products], dtype=object)
                              for label in ("brand", "section", "family")}

    def _vectors(self, name, count):
        path = self.directory / name
        if path.stat().st_size != count * self.dimension * 4:
            raise ValueError(f"Invalid vector file size: {name}")
        return np.memmap(path, mode="r", dtype="<f4", shape=(count, self.dimension))

    def status(self):
        return {"ready": True, "product_count": len(self.products), "query_count": len(self.queries),
                "dimensions": self.dimension, "languages": sorted({q["language"] for q in self.queries}),
                "model": self.manifest["model"], "modes": list(self.vectors),
                "image_count": self.manifest.get("image_count", 0),
                "filters": self.filters,
                "custom_query_available": False,
                "message": "Browse the supplied embedded queries. New text requires the exact matching encoder configuration."}

    def query_list(self, language="", search="", limit=100, offset=0):
        search = search.casefold().strip()
        rows = [q for q in self.queries if (not language or q["language"] == language)
                and (not search or search in q["text"].casefold())]
        return {"queries": rows[offset:offset + limit], "total": len(rows)}

    def search(self, query_id, mode="mixed", k=24, filters=None):
        if query_id not in self.query_lookup:
            raise ValueError("Select a query from the supplied dataset")
        if mode not in self.vectors:
            raise ValueError("Unknown embedding mode")
        if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 100:
            raise ValueError("Result count must be an integer between 1 and 100")
        filters = filters or {}
        if not isinstance(filters, dict) or set(filters).difference(self.filter_values):
            raise ValueError("Unsupported product filters")
        start = time.perf_counter()
        query_index = self.query_lookup[query_id]
        mask = np.ones(len(self.products), dtype=bool)
        for label, value in filters.items():
            if value:
                if not isinstance(value, str):
                    raise ValueError("Filter values must be text")
                mask &= self.filter_values[label] == value
        candidates = np.flatnonzero(mask)
        # Score the complete catalog, avoiding a cluster prefilter that could lose results.
        scores = np.asarray(self.vectors[mode] @ self.query_vectors[query_index])
        count = min(len(candidates), max(k, 250))
        if count:
            if count < len(candidates):
                local = np.argpartition(-scores[candidates], count - 1)[:count]
                top = candidates[local]
            else:
                top = candidates
            top = top[np.lexsort((top, -scores[top]))]
        else:
            top = np.array([], dtype=int)
        results = []
        for rank, index in enumerate(top[:k], 1):
            product = dict(self.products[int(index)])
            if product["image_url"].startswith("images/"):
                product["image_url"] = "api/" + product["image_url"]
            product.update(rank=rank, score=float(np.clip(scores[index], -1, 1)))
            results.append(product)
        return {"query": self.queries[query_index], "mode": mode,
                "search_ms": round((time.perf_counter() - start) * 1000, 2),
                "total_candidates": len(candidates), "results": results,
                "score_curve": [float(np.clip(scores[index], -1, 1)) for index in top],
                "filters": self.filters}
