"""A dependency-light HTTP interface for the SmartCut retrieval viewer."""

from __future__ import annotations

import argparse
import csv
import hmac
import json
import mimetypes
import os
import secrets
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from .data import SearchStore
from .prepare import increase_csv_limit, query_metadata

APP_ROOT = Path(__file__).resolve().parent / "web"
MAX_BODY = 16_384


def build_server(data_dir, host="127.0.0.1", port=8765, token=None):
    try:
        store = SearchStore(data_dir)
        load_error = ""
    except FileNotFoundError:
        store = None
        load_error = "The product catalog has not been prepared yet. Import both supplied CSVs, then restart the viewer."
    except (ValueError, KeyError, OSError) as error:
        store = None
        load_error = f"Prepared data could not be loaded: {error}"
    pending_queries = []
    raw_queries = Path(data_dir).parent / "raw" / "Dataset_2_search_queries.csv"
    if store is None and raw_queries.is_file():
        try:
            increase_csv_limit()
            with raw_queries.open(encoding="utf-8-sig", newline="") as source:
                pending_queries = [query_metadata(row) for row in csv.DictReader(source)]
        except (OSError, ValueError, KeyError):
            load_error += " The raw query table could not be read."
    token = token or secrets.token_urlsafe(32)

    def valid_token(candidate):
        try:
            return hmac.compare_digest(candidate.encode("ascii"), token.encode("ascii"))
        except (AttributeError, UnicodeError):
            return False

    class Handler(BaseHTTPRequestHandler):
        server_version = "SmartCut/0.1"

        def log_message(self, format, *args):
            # URLs can contain a first-use access token. Never log them.
            print(f"HTTP {self.command} {getattr(self, 'response_status', '-')}", flush=True)

        def _reply(
            self, status, data, content_type="application/json; charset=utf-8", extra_headers=None
        ):
            self.response_status = status
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cache-Control", "no-store")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' https: http: data:; style-src 'self'; script-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'self'",
            )
            for key, value in (extra_headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(data)

        def _json(self, status, obj):
            self._reply(status, json.dumps(obj, ensure_ascii=False, allow_nan=False).encode())

        def _authenticated(self):
            cookie = SimpleCookie()
            try:
                cookie.load(self.headers.get("Cookie", ""))
            except Exception:
                return False
            supplied = cookie.get("smartcut_session")
            return supplied is not None and valid_token(supplied.value)

        def _path(self):
            path = unquote(urlsplit(self.path).path)
            # Relative UI links also work below an authenticated Jupyter /proxy/ prefix.
            return path

        def do_GET(self):
            parsed = urlsplit(self.path)
            params = parse_qs(parsed.query)
            supplied = params.get("token", [""])[0]
            if supplied and valid_token(supplied):
                self._reply(
                    HTTPStatus.SEE_OTHER,
                    b"",
                    extra_headers={
                        "Location": "./",
                        "Set-Cookie": f"smartcut_session={token}; Path=/; HttpOnly; SameSite=Strict",
                    },
                )
                return
            if not self._authenticated():
                self._json(
                    HTTPStatus.UNAUTHORIZED,
                    {"error": "Open the access link printed by the viewer launcher."},
                )
                return
            path = self._path()
            if path == "/api/status":
                self._json(
                    HTTPStatus.OK,
                    store.status()
                    if store
                    else {
                        "ready": False,
                        "product_count": 0,
                        "query_count": len(pending_queries),
                        "dimensions": None,
                        "languages": sorted({q["language"] for q in pending_queries}),
                        "model": "",
                        "custom_query_available": False,
                        "message": load_error,
                    },
                )
            elif path == "/api/queries":
                if store is None and not pending_queries:
                    self._json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": load_error})
                    return
                try:
                    limit = max(1, min(2000, int(params.get("limit", [100])[0])))
                    offset = max(0, int(params.get("offset", [0])[0]))
                    language, search = (
                        params.get("language", [""])[0],
                        params.get("search", [""])[0],
                    )
                    if store is not None:
                        result = store.query_list(language, search, limit, offset)
                    else:
                        rows = [
                            q
                            for q in pending_queries
                            if (not language or q["language"] == language)
                            and (not search or search.casefold() in q["text"].casefold())
                        ]
                        result = {"queries": rows[offset : offset + limit], "total": len(rows)}
                    self._json(HTTPStatus.OK, result)
                except ValueError:
                    self._json(HTTPStatus.BAD_REQUEST, {"error": "Invalid pagination"})
            elif path.startswith("/static/"):
                self._file(APP_ROOT / "static", path[len("/static/") :])
            elif path.startswith("/api/images/"):
                self._file(Path(data_dir) / "images", path[len("/api/images/") :])
            elif path == "/" or path == "/index.html":
                self._file(APP_ROOT / "templates", "index.html")
            else:
                self._json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def _file(self, root, name):
            root = root.resolve()
            target = (root / name).resolve()
            if not target.is_relative_to(root) or not target.is_file():
                self._json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
            self._reply(
                HTTPStatus.OK,
                target.read_bytes(),
                mimetypes.guess_type(target.name)[0] or "application/octet-stream",
            )

        def do_POST(self):
            if not self._authenticated():
                self._json(HTTPStatus.UNAUTHORIZED, {"error": "Authentication required"})
                return
            # Same-site browser requests only; non-browser tooling may omit these headers.
            if self.headers.get("Sec-Fetch-Site") == "cross-site":
                self._json(HTTPStatus.FORBIDDEN, {"error": "Cross-site requests are not accepted"})
                return
            if self._path() != "/api/search":
                self._json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
            if store is None:
                self._json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": load_error})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_BODY:
                    raise ValueError("Invalid request size")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("Expected a JSON object")
                result = store.search(
                    body.get("query_id"),
                    body.get("mode", "mixed"),
                    body.get("k", 24),
                    body.get("filters"),
                )
                self._json(HTTPStatus.OK, result)
            except (ValueError, TypeError, UnicodeError) as error:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(error)})

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    server.smartcut_token = token
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=os.environ.get("SMARTCUT_DATA", "../data/processed"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = build_server(args.data, args.host, args.port)
    print(
        f"SmartCut viewer: http://127.0.0.1:{server.server_port}/?token={server.smartcut_token}",
        flush=True,
    )
    prefix = os.environ.get("JUPYTERHUB_SERVICE_PREFIX", "")
    if prefix.startswith("/"):
        print(
            f"Jupyter browser path: {prefix.rstrip('/')}/proxy/{server.server_port}/?token={server.smartcut_token}",
            flush=True,
        )
    print(
        "Bind an SSH tunnel to this loopback port to access it from your laptop. Ctrl+C stops the server.",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
