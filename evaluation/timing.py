"""Time one warm, cached query at a time on the complete catalogue."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from threadpoolctl import threadpool_limits

from smartcut import cutoff, rank
from smartcut.data import SearchStore

from .pools import read_pairs


def benchmark(store, query_ids):
    """Time the deployed rank function. Also time the cutoff by itself."""
    ids = sorted(query_ids)
    if not ids:
        raise ValueError("No queries to time")
    np.random.default_rng(421).shuffle(ids)
    image, joint = store.vectors["image"], store.vectors["mixed"]
    elapsed = []
    with threadpool_limits(limits=1):
        for qid in ids[:5] + ids:
            query = store.query_vectors[store.query_lookup[qid]]
            start = perf_counter_ns()
            photo_scores = image @ query
            joint_scores = joint @ query
            scored = perf_counter_ns()
            result = rank(photo_scores, joint_scores)
            returned = result.selected
            end = perf_counter_ns()
            k = cutoff(photo_scores)
            selected = result.order[:k]
            stop = perf_counter_ns()
            if len(selected) != len(returned):
                raise RuntimeError("Inconsistent prefix lengths")
            elapsed.append([scored - start, end - scored, end - start, stop - end])
    times = np.array(elapsed[-len(ids) :]) / 1e6
    names = ("cosines", "rank_and_cut", "cached_query_to_prefix", "cutoff_only_repeat")
    return {
        "platform": platform.platform(),
        "numpy": np.__version__,
        "queries": len(ids),
        "catalogue_size": len(image),
        "warmup": min(len(ids), 5),
        "milliseconds": {
            name: dict(median=float(np.median(t)), p95=float(np.percentile(t, 95)))
            for name, t in zip(names, times.T)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path, help="Query IDs only")
    args = parser.parse_args()
    ids = read_pairs(args.reference).query_id.unique()
    print(json.dumps(benchmark(SearchStore(args.data), ids), indent=2))


if __name__ == "__main__":
    main()
