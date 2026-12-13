"""Stream the supplied CSVs into normalized float32 vectors and image assets.

Usage: python -m smartcut.prepare --catalog CATALOG.csv --queries QUERIES.csv
       --output ../data/processed
"""

from __future__ import annotations

import argparse
import ast
import base64
import csv
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

SCHEMA_VERSION = 1
VECTOR_COLUMNS = {"mixed": "MIXED_EMBEDING", "image": "IMAGE_EMBEDING"}


def increase_csv_limit():
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit //= 10


def parse_vector(value, dimension=None):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            value = ast.literal_eval(value)
    vector = np.asarray(value, dtype=np.float32)
    if vector.ndim != 1 or vector.size == 0:
        raise ValueError("An embedding must be a nonempty one-dimensional array")
    if dimension is not None and vector.size != dimension:
        raise ValueError(f"Embedding dimension {vector.size} does not match {dimension}")
    if not np.isfinite(vector).all():
        raise ValueError("Embedding contains a non-finite value")
    norm = float(np.linalg.norm(vector))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError("Embedding has zero or invalid norm")
    return np.asarray(vector / norm, dtype="<f4")


def text(row, name):
    return str(row.get(name) or "").strip()


def query_metadata(row):
    query_text, language = text(row, "SEARCH_QUERY"), text(row, "LANGUAGE")
    if not query_text or not language:
        raise ValueError("Missing query text or language")
    identifier = hashlib.sha256((language + "\0" + query_text).encode()).hexdigest()[:20]
    return {
        "id": identifier,
        "text": query_text,
        "language": language,
        "searches": int(float(row.get("SEARCHES") or 0)),
        "word_count": len(query_text.split()),
    }


def safe_image(value, image_dir, row_number):
    """Keep supplied HTTPS image URLs, or materialize actual embedded image bytes."""
    value = str(value or "").strip()
    if not value:
        return ""
    if value.startswith("{"):
        try:
            obj = json.loads(value)
            value = str(
                next((obj[k] for k in ("url", "URL", "src", "data", "base64") if obj.get(k)), "")
            )
        except (ValueError, TypeError):
            return ""
    parsed = urlsplit(value)
    if parsed.scheme == "https" and parsed.hostname and not parsed.username and not parsed.password:
        return value
    if parsed.scheme == "http" and parsed.hostname and not parsed.username and not parsed.password:
        return value
    if value.startswith("data:image/"):
        header, separator, value = value.partition(",")
        if not separator or ";base64" not in header:
            return ""
    elif len(value) < 100 or re.search(r"[^A-Za-z0-9+/=\s]", value):
        return ""
    if len(value) > 28_000_000:
        raise ValueError("Embedded image exceeds the 20 MiB limit")
    try:
        raw = base64.b64decode(re.sub(r"\s+", "", value), validate=True)
    except (ValueError, TypeError):
        return ""
    extension = None
    if raw.startswith(b"\xff\xd8\xff"):
        extension = "jpg"
    elif raw.startswith(b"\x89PNG\r\n\x1a\n"):
        extension = "png"
    elif raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
        extension = "webp"
    elif raw.startswith((b"GIF87a", b"GIF89a")):
        extension = "gif"
    if extension is None:
        return ""
    name = f"{row_number:07d}.{extension}"
    (image_dir / name).write_bytes(raw)
    return f"images/{name}"


def file_info(path):
    stat = path.stat()
    return {"filename": path.name, "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def prepare(catalog, queries, output):
    increase_csv_limit()
    catalog, queries, output = Path(catalog), Path(queries), Path(output)
    if output.exists():
        if output.is_dir() and not output.is_symlink() and not any(output.iterdir()):
            output.rmdir()  # Accept the empty directory created by the team scaffold.
        else:
            raise FileExistsError(
                f"{output} already exists; choose a new output folder to preserve it"
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(output.name + f".building-{os.getpid()}")
    staging.mkdir()
    images = staging / "images"
    images.mkdir()
    dimension = None
    models, identifiers, products = set(), set(), []
    started = time.time()
    image_count = 0
    handles = {}
    try:
        with catalog.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            required = {"FIRST_GLOBAL_PARENT", "ID_COLOR", *VECTOR_COLUMNS.values()}
            missing = required.difference(reader.fieldnames or [])
            if missing:
                raise ValueError(f"Catalog is missing columns: {', '.join(sorted(missing))}")
            handles = {
                mode: (staging / f"products_{mode}.f32").open("wb") for mode in VECTOR_COLUMNS
            }
            for row_number, row in enumerate(reader):
                if not text(row, "FIRST_GLOBAL_PARENT") or not text(row, "ID_COLOR"):
                    raise ValueError(f"Missing product-color identifier at row {row_number + 2}")
                key = text(row, "FIRST_GLOBAL_PARENT") + ":" + text(row, "ID_COLOR")
                if key in identifiers:
                    raise ValueError(
                        f"Duplicate product-color identifier at row {row_number + 2}: {key}"
                    )
                identifiers.add(key)
                model = text(row, "MODEL")
                if model:
                    models.add(model)
                if len(models) > 1:
                    raise ValueError(
                        "Catalog mixes embedding models; separate them before retrieval"
                    )
                for mode, column in VECTOR_COLUMNS.items():
                    try:
                        vector = parse_vector(row[column], dimension)
                    except Exception as error:
                        raise ValueError(
                            f"Catalog row {row_number + 2}, {column}: {error}"
                        ) from error
                    if dimension is None:
                        dimension = vector.size
                    handles[mode].write(vector.tobytes())
                image_url = safe_image(row.get("IMAGE"), images, row_number)
                image_count += bool(image_url)
                products.append(
                    {
                        "id": key,
                        "title": text(row, "WEBSITE_NAME")
                        or text(row, "DESC_COMMERCIAL")
                        or text(row, "DESC_PRODUCT_ENG")
                        or key,
                        "description": text(row, "WEBSITE_DESCRIPTION") or text(row, "TEXT"),
                        "brand": text(row, "DESC_BRAND"),
                        "section": text(row, "DESC_SECTION_ENG"),
                        "family": text(row, "DESC_FAMILY_ENG"),
                        "color": text(row, "DESC_COLOR_ENG"),
                        "price": text(row, "BASE_PRICE"),
                        "composition": text(row, "COMPOSITION"),
                        "image_url": image_url,
                        "campaign": text(row, "DESC_CAMPAIGN"),
                        "product_type": text(row, "DESC_PRODUCT_ENG"),
                        "image_asset_id": text(row, "IMAGE_ASSET_ID"),
                    }
                )
                if (row_number + 1) % 1000 == 0:
                    print(
                        f"Catalog: {row_number + 1:,} products ({time.time() - started:.1f}s)",
                        flush=True,
                    )
        for handle in handles.values():
            handle.close()
        if not products:
            raise ValueError("The catalog has no products")
        query_rows, query_ids = [], set()
        with (
            queries.open(encoding="utf-8-sig", newline="") as source,
            (staging / "queries.f32").open("wb") as vectors,
        ):
            reader = csv.DictReader(source)
            missing = {"SEARCH_QUERY", "LANGUAGE", "EMBEDDING"}.difference(reader.fieldnames or [])
            if missing:
                raise ValueError(f"Query CSV is missing columns: {', '.join(sorted(missing))}")
            for row_number, row in enumerate(reader):
                metadata = query_metadata(row)
                identifier = metadata["id"]
                if identifier in query_ids:
                    raise ValueError(f"Duplicate query at row {row_number + 2}")
                query_ids.add(identifier)
                try:
                    vectors.write(parse_vector(row["EMBEDDING"], dimension).tobytes())
                except Exception as error:
                    raise ValueError(f"Query row {row_number + 2}: {error}") from error
                query_rows.append(metadata)
        if not query_rows:
            raise ValueError("The query CSV has no queries")
        for filename, data in (("products.json", products), ("queries.json", query_rows)):
            (staging / filename).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "product_count": len(products),
            "query_count": len(query_rows),
            "dimensions": int(dimension),
            "model": next(iter(models), "Not specified in catalog"),
            "modes": list(VECTOR_COLUMNS),
            "normalized": True,
            "image_count": image_count,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "sources": {"catalog": file_info(catalog), "queries": file_info(queries)},
            "query_encoding": "Supplied query vectors; exact encoder instructions have not been independently verified.",
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        staging.rename(output)
        print(json.dumps(manifest, indent=2), flush=True)
        return manifest
    except BaseException:
        for handle in handles.values():
            handle.close()
        # Only this invocation's incomplete staging tree is removed.
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", required=True, type=Path)
    parser.add_argument("--queries", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.catalog, args.queries, args.output)


if __name__ == "__main__":
    main()
