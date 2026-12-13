"""Small synthetic integration tests; no proprietary data or network services required."""

from __future__ import annotations

import base64
import contextlib
import csv
import hashlib
import http.client
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urljoin

import numpy as np

from smartcut.data import SearchStore
from smartcut.prepare import parse_vector, prepare, safe_image
from smartcut.server import build_server


def product(identifier, mixed, image, brand="Zara", section="Woman", family="Dress"):
    return {
        "FIRST_GLOBAL_PARENT": identifier,
        "ID_COLOR": "red",
        "MODEL": "fixture-model",
        "MIXED_EMBEDING": json.dumps(mixed),
        "IMAGE_EMBEDING": json.dumps(image),
        "WEBSITE_NAME": "Product " + identifier,
        "DESC_BRAND": brand,
        "DESC_SECTION_ENG": section,
        "DESC_FAMILY_ENG": family,
        "IMAGE": "https://example.invalid/image.png",
    }


PRODUCTS = [
    product("A", [10, 0, 0], [0, 2, 0]),
    product("B", [6, 8, 0], [1, 0, 0], family="Top"),
    product("C", [0, 5, 0], [3, 4, 0], brand="Massimo", section="Man", family="Shirt"),
    product("D", [-4, 0, 0], [-1, 0, 0], section="Man", family="Top"),
    product("E", [4, 0, 3], [0, 0, 5]),
]
QUERIES = [
    {"SEARCH_QUERY": "red dress", "LANGUAGE": "en", "EMBEDDING": "[2, 0, 0]", "SEARCHES": "4"},
    {"SEARCH_QUERY": "camisa  azul", "LANGUAGE": "es", "EMBEDDING": "[0, 3, 0]", "SEARCHES": "1"},
]


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare_fixture(root, products=None, queries=None, name="prepared"):
    catalog, query_file = root / (name + "-catalog.csv"), root / (name + "-queries.csv")
    write_csv(catalog, PRODUCTS if products is None else products)
    write_csv(query_file, QUERIES if queries is None else queries)
    with contextlib.redirect_stdout(io.StringIO()):
        prepare(catalog, query_file, root / name)
    return root / name


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.directory = prepare_fixture(self.root)
        self.store = SearchStore(self.directory)
        self.query_id = self.store.queries[0]["id"]

    def test_full_catalog_cosine_ranking_for_both_modes(self):
        mixed = self.store.search(self.query_id, "mixed", 5)
        image = self.store.search(self.query_id, "image", 5)
        self.assertEqual(
            [p["id"] for p in mixed["results"]], ["A:red", "E:red", "B:red", "C:red", "D:red"]
        )
        self.assertEqual(
            [p["id"] for p in image["results"]], ["B:red", "C:red", "A:red", "E:red", "D:red"]
        )
        np.testing.assert_allclose(
            [p["score"] for p in mixed["results"]], [1, 0.8, 0.6, 0, -1], atol=1e-6
        )
        np.testing.assert_allclose(
            [p["score"] for p in image["results"]], [1, 0.6, 0, 0, -1], atol=1e-6
        )
        np.testing.assert_allclose(
            np.linalg.norm(self.store.vectors["mixed"], axis=1), 1, atol=1e-6
        )
        self.assertEqual(mixed["total_candidates"], len(PRODUCTS))

    def test_smartcut_preview_is_independent_of_the_cutoff(self):
        short = self.store.search(self.query_id, "smartcut", 1)
        long = self.store.search(self.query_id, "smartcut", 5)
        self.assertEqual(short["selected_count"], long["selected_count"])
        self.assertEqual(long["selected_count"], 1)
        self.assertEqual(long["results"][:1], short["results"])
        self.assertEqual(long["results"][0]["id"], "B:red")
        self.assertEqual(len(long["results"]), 5)
        # The two dresses have tied photo scores. Both should be selected
        # even though the preview only shows the first product.
        tied = self.store.search(self.query_id, "smartcut", 1, {"family": "Dress"})
        self.assertEqual(tied["selected_count"], 2)
        self.assertEqual(len(tied["results"]), 1)
        empty = self.store.search(self.query_id, "smartcut", 1, {"brand": "Unknown"})
        self.assertEqual(empty["selected_count"], 0)
        self.assertEqual(empty["results"], [])

    def test_filters_intersect_and_unknown_values_return_no_products(self):
        result = self.store.search(
            self.query_id, k=5, filters={"brand": "Zara", "section": "Woman", "family": "Dress"}
        )
        self.assertEqual([p["id"] for p in result["results"]], ["A:red", "E:red"])
        self.assertEqual(result["total_candidates"], 2)
        self.assertEqual(result["filters"]["families"], ["Dress", "Shirt", "Top"])
        self.assertNotIn("familys", result["filters"])
        empty = self.store.search(self.query_id, filters={"brand": "No matching brand"})
        self.assertEqual(empty["results"], [])
        self.assertEqual(empty["score_curve"], [])

    def test_query_and_product_identity_survive_input_reordering(self):
        other = SearchStore(
            prepare_fixture(
                self.root, list(reversed(PRODUCTS)), list(reversed(QUERIES)), "reordered"
            )
        )
        self.assertEqual({q["id"] for q in self.store.queries}, {q["id"] for q in other.queries})
        expected = hashlib.sha256("en\0red dress".encode()).hexdigest()[:20]
        self.assertEqual(self.query_id, expected)
        self.assertEqual(other.search(expected, k=1)["results"][0]["id"], "A:red")
        self.assertEqual(self.store.queries[1]["word_count"], 2)

    def test_query_search_and_language_filters(self):
        result = self.store.query_list(language="es", search="CAMISA")
        self.assertEqual(result["total"], 1)
        self.assertEqual(result["queries"][0]["text"], "camisa  azul")
        self.assertEqual(self.store.query_list(limit=1, offset=1)["queries"][0]["language"], "es")

    def test_reject_invalid_search_inputs(self):
        for kwargs in (
            {"mode": "unknown"},
            {"k": True},
            {"k": 0},
            {"k": 101},
            {"k": "5"},
            {"filters": {"not_a_filter": "x"}},
            {"filters": {"brand": ["Zara"]}},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises((ValueError, TypeError)):
                self.store.search(self.query_id, **kwargs)
        with self.assertRaises(ValueError):
            self.store.search("unknown-query")


class PreparationValidationTests(unittest.TestCase):
    def test_reject_zero_nonfinite_nested_and_mismatched_vectors(self):
        for vector in ("[0, 0, 0]", "[NaN, 0, 0]", "[1, 2]", "[[1, 0, 0]]", "[]"):
            with self.subTest(vector=vector), self.assertRaises(ValueError):
                parse_vector(vector, 3)

    def test_reject_corrupt_catalog_and_query_csvs_without_partial_output(self):
        cases = []
        duplicate_products = [dict(row) for row in PRODUCTS] + [dict(PRODUCTS[0])]
        cases.append((duplicate_products, QUERIES, "Duplicate product"))
        cases.append((PRODUCTS, QUERIES + [dict(QUERIES[0])], "Duplicate query"))
        for field, value in (
            ("MIXED_EMBEDING", "[1, 0]"),
            ("IMAGE_EMBEDING", "[0, 0, 0]"),
            ("MODEL", "other-model"),
        ):
            rows = [dict(row) for row in PRODUCTS]
            rows[1][field] = value
            cases.append((rows, QUERIES, "Catalog"))
        rows = [dict(row) for row in QUERIES]
        rows[1]["EMBEDDING"] = "[0, 1]"
        cases.append((PRODUCTS, rows, "Query row"))
        for products, queries, error in cases:
            with self.subTest(error=error), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                with self.assertRaisesRegex(ValueError, error):
                    prepare_fixture(root, products, queries)
                self.assertFalse((root / "prepared").exists())
                self.assertFalse(list(root.glob("*.building-*")))

    def test_embedded_image_materialization_and_unsafe_url_rejection(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            payload = b"\x89PNG\r\n\x1a\n" + b"synthetic fixture only"
            uri = "data:image/png;base64," + base64.b64encode(payload).decode()
            self.assertEqual(safe_image(uri, directory, 3), "images/0000003.png")
            self.assertEqual((directory / "0000003.png").read_bytes(), payload)
            for value in (
                "javascript:alert(1)",
                "file:///etc/passwd",
                "https://user:pass@example.invalid/x",
                "data:image/svg+xml;base64,PHN2Zy8+",
            ):
                with self.subTest(value=value):
                    self.assertEqual(safe_image(value, directory, 4), "")

    def test_missing_identity_fields_are_rejected(self):
        for field in ("FIRST_GLOBAL_PARENT", "ID_COLOR", "SEARCH_QUERY", "LANGUAGE"):
            products = [dict(row) for row in PRODUCTS]
            queries = [dict(row) for row in QUERIES]
            rows = products if field in products[0] else queries
            rows[0][field] = "   "
            with self.subTest(field=field), tempfile.TemporaryDirectory() as temporary:
                with self.assertRaises(ValueError):
                    prepare_fixture(Path(temporary), products, queries)


class HttpIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.directory = prepare_fixture(self.root)
        self.query_id = SearchStore(self.directory).queries[0]["id"]

        # Exercise the actual HTTP handler with raw HTTP bytes without opening a
        # listener, which is disallowed by some local execution sandboxes.
        class MemoryServer:
            def __init__(self, address, handler):
                self.server_address = address
                self.server_port = address[1]
                self.RequestHandlerClass = handler

        with patch("smartcut.server.ThreadingHTTPServer", MemoryServer):
            self.server = build_server(self.directory, port=0, token="synthetic-test-token")
        self.cookie = "smartcut_session=synthetic-test-token"

    def request(self, method, path, body=None, authenticated=True, headers=None):
        sent_headers = {"Cookie": self.cookie} if authenticated else {}
        if body is not None and not isinstance(body, (str, bytes)):
            body = json.dumps(body)
            sent_headers["Content-Type"] = "application/json"
        body = body.encode() if isinstance(body, str) else (body or b"")
        if body:
            sent_headers["Content-Length"] = str(len(body))
        sent_headers.update(headers or {})
        raw = (
            f"{method} {path} HTTP/1.0\r\nHost: localhost\r\n"
            + "".join(f"{name}: {value}\r\n" for name, value in sent_headers.items())
            + "\r\n"
        ).encode("latin1") + body

        class MemorySocket:
            def __init__(self, contents):
                self.input = io.BytesIO(contents)
                self.output = bytearray()

            def makefile(self, *args, **kwargs):
                return self.input

            def sendall(self, data):
                self.output.extend(data)

        socket = MemorySocket(raw)
        with contextlib.redirect_stdout(io.StringIO()):
            self.server.RequestHandlerClass(socket, ("127.0.0.1", 12345), self.server)
        response = http.client.HTTPResponse(MemorySocket(bytes(socket.output)))
        response.begin()
        return response.status, dict(response.getheaders()), response.read()

    def test_all_data_routes_require_authentication(self):
        for path in ("/", "/api/status", "/api/queries", "/api/images/anything.png"):
            with self.subTest(path=path):
                self.assertEqual(self.request("GET", path, authenticated=False)[0], 401)
        self.assertEqual(
            self.request("POST", "/api/search", {"query_id": self.query_id}, authenticated=False)[
                0
            ],
            401,
        )

    def test_access_link_sets_session_and_removes_token(self):
        status, headers, _ = self.request(
            "GET", "/?token=synthetic-test-token", authenticated=False
        )
        self.assertEqual(status, 303)
        self.assertEqual(
            urljoin("http://localhost:8765/?token=x", headers["Location"]), "http://localhost:8765/"
        )
        self.assertEqual(
            urljoin(
                "https://jupyter.example/user/student/proxy/8765/?token=x", headers["Location"]
            ),
            "https://jupyter.example/user/student/proxy/8765/",
        )
        self.assertIn("HttpOnly", headers["Set-Cookie"])
        self.assertIn("SameSite=Strict", headers["Set-Cookie"])
        self.assertNotIn("token", headers["Location"])

    def test_malformed_unicode_credentials_are_rejected(self):
        self.assertEqual(self.request("GET", "/?token=%C3%A9", authenticated=False)[0], 401)
        self.assertEqual(
            self.request(
                "GET",
                "/api/status",
                authenticated=False,
                headers={"Cookie": 'smartcut_session="é"'},
            )[0],
            401,
        )

    def test_authenticated_status_query_listing_and_search(self):
        status, headers, body = self.request("GET", "/api/status")
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(body)["ready"])
        self.assertEqual(headers["Referrer-Policy"], "no-referrer")
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertIn("object-src 'none'", headers["Content-Security-Policy"])
        status, _, body = self.request("GET", "/api/queries?language=en&search=RED")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["total"], 1)
        status, _, body = self.request("POST", "/api/search", {"query_id": self.query_id, "k": 2})
        self.assertEqual(status, 200)
        self.assertEqual([p["id"] for p in json.loads(body)["results"]], ["A:red", "E:red"])

    def test_browser_assets_and_smartcut_response(self):
        for path, marker in [
            ("/", b'data-mode="smartcut"'),
            ("/static/app.js", b"selected_count"),
            ("/static/styles.css", b".topbar"),
        ]:
            status, _, body = self.request("GET", path)
            self.assertEqual(status, 200)
            self.assertIn(marker, body)
        status, _, body = self.request(
            "POST", "/api/search", {"query_id": self.query_id, "mode": "smartcut", "k": 3}
        )
        self.assertEqual(status, 200)
        payload = json.loads(body)
        self.assertEqual(payload["selected_count"], 1)
        self.assertEqual(len(payload["results"]), 3)

    def test_cross_site_post_and_bad_bodies_are_rejected(self):
        self.assertEqual(
            self.request(
                "POST",
                "/api/search",
                {"query_id": self.query_id},
                headers={"Sec-Fetch-Site": "cross-site"},
            )[0],
            403,
        )
        for body in (
            "{bad json",
            "[]",
            "null",
            json.dumps({"query_id": ["bad-id"]}),
            json.dumps({"query_id": self.query_id, "k": True}),
        ):
            with self.subTest(body=body):
                self.assertEqual(self.request("POST", "/api/search", body)[0], 400)
        self.assertEqual(self.request("POST", "/api/search", "x" * 17000)[0], 400)

    def test_raw_data_and_traversal_are_unavailable(self):
        for path in (
            "/api/images/../manifest.json",
            "/api/images/%2e%2e%2fmanifest.json",
            "/api/images/%252e%252e%252fmanifest.json",
            "/static/%2e%2e/smartcut/server.py",
            "/products.json",
            "/queries.f32",
            "/manifest.json",
        ):
            with self.subTest(path=path):
                status, _, body = self.request("GET", path)
                self.assertEqual(status, 404)
                self.assertNotIn(b"fixture-model", body)
        # A symlink must not escape the images root either.
        (self.directory / "images" / "escape.json").symlink_to(self.directory / "manifest.json")
        self.assertEqual(self.request("GET", "/api/images/escape.json")[0], 404)


if __name__ == "__main__":
    unittest.main()
