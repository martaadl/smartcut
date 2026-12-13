"""Run a small example, or search all products for a precomputed query."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import SearchStore
from .retrieval import rank


def demo() -> None:
    # Hand-written similarity values. The number of available rows is identical.
    for query, photo, joint in [
        ("trousers", [0.51, 0.49, 0.46, 0.42, 0.21], [0.44, 0.39, 0.22, 0.55, 0.20]),
        ("black pleated trousers", [0.51, 0.40, 0.36, 0.30, 0.21], [0.52, 0.41, 0.26, 0.34, 0.22]),
    ]:
        result = rank(photo, joint)
        print(
            f"{query} | {len(photo)} candidates | K={result.k} | returned rows {result.selected.tolist()}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="Run two synthetic queries without data or API access")
    search = commands.add_parser("search", help="Return the complete adaptive result list as JSON")
    search.add_argument("--data", type=Path, required=True)
    search.add_argument("--query-id", required=True)
    args = parser.parse_args()
    if args.command == "demo":
        demo()
        return
    store = SearchStore(args.data)
    if args.query_id not in store.query_lookup:
        parser.error("Unknown query ID. Use an id from queries.json")
    q = store.query_vectors[store.query_lookup[args.query_id]]
    result = rank(store.vectors["image"] @ q, store.vectors["mixed"] @ q)
    ids = [store.products[i]["id"] for i in result.selected]
    print(json.dumps({"query_id": args.query_id, "k": result.k, "variant_ids": ids}))


if __name__ == "__main__":
    main()
