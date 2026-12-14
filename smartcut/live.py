"""Search a local Inditex catalogue with new text or a supplied query."""

import argparse
import getpass
import json
import os
import secrets
import sys
import threading
import time
import webbrowser
from collections import OrderedDict
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

import numpy as np

from .data import SearchStore
from .prepare import prepare
from .retrieval import MARGIN, OFFSET, PHOTO_WEIGHT, rank_with_components

MODEL = "gemini-embedding-2"
ENDPOINT = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:embedContent"
DIMENSION = 3072
WEB = Path(__file__).parent / "web"
ASSETS = {
    "/": ("templates/live.html", "text/html"),
    "/live.js": ("static/live.js", "application/javascript"),
    "/live.css": ("static/live.css", "text/css"),
}
PAGE_SIZE = 24


class LiveError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def embed(text, key):
    """Send only the submitted text. Never send catalogue data to the encoder."""
    request = Request(
        ENDPOINT,
        data=json.dumps({"content": {"parts": [{"text": text}]}}).encode(),
        headers={"x-goog-api-key": key, "Content-Type": "application/json"},
    )
    try:
        with build_opener(NoRedirect).open(request, timeout=12) as response:
            body = json.load(response)
        if body.get("truncated"):
            raise LiveError(400, "Please shorten your search.")
        return body["embedding"]["values"]
    except HTTPError as exc:
        if exc.code == 429:
            raise LiveError(
                429, "The embedding service is busy. Try a saved query or wait a minute."
            ) from None
        raise LiveError(
            502, "Google could not encode the query. Check your Gemini API key and model access."
        ) from None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        raise LiveError(502, "Could not reach the embedding service. Try again shortly.") from None


def normalise(values, dimension):
    try:
        v = np.asarray(values, dtype=np.float64)
        if v.shape == (dimension,) and np.all(np.isfinite(v)):
            norm = np.linalg.norm(v)
            if np.isfinite(norm) and norm > 0:
                return (v / norm).astype(np.float32)
    except (ValueError, TypeError, OverflowError):
        pass
    raise LiveError(502, "The embedding does not match the catalogue.")


def clean(text):
    if not isinstance(text, str) or len(text) > 256 or not text.strip():
        raise LiveError(400, "Enter a search of 1 to 256 characters.")
    return text.strip()


class LiveSearch:
    """Keep the query vectors in memory. Never write search history to the catalogue."""

    def __init__(self, store, encoder=None, limit=50):
        self.store = store
        self.encoder = encoder
        self.limit = limit
        self.attempts = 0
        self.lock = threading.Lock()
        self.cache = OrderedDict()
        self.saved = {}
        for i, q in enumerate(store.queries):
            self.saved.setdefault(q["text"].strip().casefold(), i)
        self.examples = self._examples()

    def _examples(self):
        # Locate a few different garment types in the supplied query table.
        # No query rows, product ids or embeddings are bundled with the demo.
        examples = []
        for language, word in (
            ("en", "dress"),
            ("it", "camicia"),
            ("fr", "bott"),
            ("es", "abrigo"),
        ):
            for q in self.store.queries:
                text = q["text"].strip().lower()
                if (
                    q["language"] == language
                    and word in text
                    and "  " not in text
                    and 10 <= len(text) <= 30
                ):
                    examples.append((text, language))
                    break
        if not examples:
            examples = [(q["text"], q["language"]) for q in self.store.queries[:4]]
        cards = []
        for text, language in examples:
            result = self.search(text)
            cards.append(
                {
                    "text": text,
                    "language": language,
                    "image": result["products"][0]["image"],
                    "selected": result["selected"],
                }
            )
        return cards

    def status(self):
        return {
            "count": len(self.store.products),
            "examples": self.examples,
            "saved": [self.store.queries[i]["text"] for i in self.saved.values()],
            "live": self.encoder is not None,
            "weight": PHOTO_WEIGHT,
            "offset": OFFSET,
            "margin": MARGIN,
        }

    def _lookup(self, text, offset):
        saved = self.saved.get(text.casefold())
        if saved is not None:
            return self.store.query_vectors[saved], "saved"
        if text in self.cache:
            self.cache.move_to_end(text)
            return self.cache[text], "cached"
        if offset:
            raise LiveError(409, "Run this search again to load more products.")
        if self.encoder is None:
            raise LiveError(
                400, "Pick a saved query, or restart with a Gemini API key for new text."
            )
        if self.attempts >= self.limit:
            raise LiveError(429, "Session limit reached. Saved and recent queries still work.")
        self.attempts += 1
        vector = normalise(self.encoder(text), self.store.dimension)
        self.cache[text] = vector
        if len(self.cache) > 64:
            self.cache.popitem(last=False)
        return vector, "live"

    def search(self, text, offset=0):
        text = clean(text)
        if type(offset) is not int or not 0 <= offset < len(self.store.products):
            raise LiveError(400, "Invalid page offset.")
        start = time.perf_counter()
        with self.lock:
            vector, source = self._lookup(text, offset)
        photo = self.store.vectors["image"] @ vector
        joint = self.store.vectors["mixed"] @ vector
        ranking, photo_ranks, joint_ranks = rank_with_components(photo, joint)
        k = ranking.k

        def card(i):
            j = int(ranking.order[i])
            product = self.store.products[j]
            url = product.get("image_url") or ""
            parts = urlsplit(url)
            if parts.scheme != "https" or parts.hostname not in {
                "static.zara.net",
                "static.inditex.com",
            }:
                url = ""
            return {
                "rank": i + 1,
                "image": url,
                "title": product.get("title") if product.get("title") != product.get("id") else "",
                "family": product.get("family", ""),
                "colour": product.get("color", ""),
                "brand": product.get("brand", ""),
                "photo_rank": int(photo_ranks[j]),
                "joint_rank": int(joint_ranks[j]),
                "photo_score": float(photo[j]),
            }

        return {
            "text": text,
            "selected": k,
            "source": source,
            "best": float(photo.max()),
            "products": [card(i) for i in range(offset, min(offset + PAGE_SIZE, k))],
            "boundary": [card(i) for i in range(max(k - 4, 0), min(k + 4, len(photo)))],
            "ms": round((time.perf_counter() - start) * 1000),
        }


def server_for(engine, port):
    """Give this browser a session cookie. Only listen on the loopback interface."""
    token = secrets.token_urlsafe(32)
    session = secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        server_version = "SmartCut"
        sys_version = ""
        timeout = 18

        def log_message(self, *args):
            pass  # The first URL contains a private session token.

        def reply(self, status, payload, kind="application/json", *, login=False):
            data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "private, no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' https://static.zara.net https://static.inditex.com; "
                "object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
            )
            if login:
                self.send_header("Location", "/")
                self.send_header(
                    "Set-Cookie",
                    f"sc_{self.server.server_port}={session}; HttpOnly; Path=/; SameSite=Strict",
                )
            self.end_headers()
            self.wfile.write(data)

        def local(self):
            return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

        def authorised(self):
            cookies = SimpleCookie()
            try:
                cookies.load(self.headers.get("Cookie", ""))
                supplied = cookies[f"sc_{self.server.server_port}"].value
                return self.local() and secrets.compare_digest(supplied, session)
            except (CookieError, KeyError, TypeError, ValueError):
                return False

        def do_GET(self):
            parsed = urlsplit(self.path)
            supplied = parse_qs(parsed.query).get("token", [""])[0]
            if (
                self.local()
                and parsed.path == "/"
                and secrets.compare_digest(supplied.encode(), token.encode())
            ):
                return self.reply(303, b"", login=True)
            if not self.authorised():
                return self.reply(
                    401,
                    b"Open the private link printed by SmartCut in your terminal.",
                    "text/plain",
                )
            if parsed.path in ASSETS:
                name, kind = ASSETS[parsed.path]
                return self.reply(200, (WEB / name).read_bytes(), kind)
            if parsed.path == "/api/status":
                return self.reply(200, engine.status())
            self.reply(404, {})

        def do_POST(self):
            if not self.authorised():
                return self.reply(401, {"error": "Reopen the link in your terminal."})
            if (
                self.headers.get("Sec-Fetch-Site", "same-origin") not in {"same-origin", "none"}
                or self.headers.get("Origin", f"http://{self.headers['Host']}")
                != f"http://{self.headers['Host']}"
                or self.headers.get_content_type() != "application/json"
            ):
                return self.reply(403, {"error": "Use the local search page."})
            if self.path != "/api/search":
                return self.reply(404, {})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 4096:
                    raise ValueError
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError
                self.reply(200, engine.search(body.get("text"), body.get("offset", 0)))
            except LiveError as exc:
                self.reply(exc.status, {"error": str(exc)})
            except (ValueError, TypeError, RecursionError):
                self.reply(400, {"error": "Check your search and try again."})

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    return server, f"http://127.0.0.1:{server.server_port}/?token={token}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--csv-dir", type=Path, help="Prepare --data from both original CSVs if missing"
    )
    parser.add_argument("--port", type=int, default=0, help="Local port (default: pick a free one)")
    parser.add_argument("--limit", type=int, default=50, help="Maximum new embeddings per run")
    parser.add_argument("--saved-only", action="store_true", help="Never contact Google")
    parser.add_argument(
        "--no-browser", action="store_true", help="Print the link without opening it"
    )
    args = parser.parse_args()
    if args.limit < 1 or not 0 <= args.port <= 65535:
        parser.error("Use a positive query allowance and a valid port.")
    if not (args.data / "manifest.json").exists():
        if not args.csv_dir:
            parser.error(
                "Pass --csv-dir with the two Inditex CSVs or --data with a prepared folder."
            )
        catalog = args.csv_dir / "Dataset_1_catalog.csv"
        queries = args.csv_dir / "Dataset_2_search_queries.csv"
        if not catalog.is_file() or not queries.is_file():
            parser.error(f"Expected {catalog.name} and {queries.name} in {args.csv_dir}.")
        prepare(catalog, queries, args.data)
    store = SearchStore(args.data)
    configured = os.environ.pop("GEMINI_API_KEY", "").strip()
    key = ""
    if not args.saved_only:
        key = configured
        if not key and sys.stdin.isatty():
            key = getpass.getpass("Gemini API key (press Enter for saved queries only) ").strip()
        if key and store.dimension != DIMENSION:
            parser.error(
                "New queries need the 3,072-dimensional Inditex catalogue. Try --saved-only."
            )

    def encode(text):
        return embed(text, key)

    engine = LiveSearch(store, encode if key else None, args.limit)
    server, url = server_for(engine, args.port)
    print(f"SmartCut  {len(store.products):,} products  ·  {len(store.queries):,} saved queries")
    if key:
        print(f"New search text goes to {MODEL} (up to {args.limit} requests).")
    else:
        print("Saved queries only. Set GEMINI_API_KEY to search with new text.")
    print("Keep this terminal open. Press Ctrl+C to stop.", flush=True)
    print(url, flush=True)
    try:
        if not args.no_browser:
            webbrowser.open(url)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
