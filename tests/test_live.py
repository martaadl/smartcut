"""Test the interactive search using synthetic vectors and a local HTTP client only."""

import io
import json
import threading
import unittest
from http.client import HTTPConnection
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.error import HTTPError

import numpy as np

from smartcut.live import PAGE_SIZE, LiveError, LiveSearch, embed, normalise, server_for
from smartcut.retrieval import rank


def store(size=5):
    photo = np.array([0.51, 0.49, 0.46, 0.42, 0.21])
    mixed = np.array([0.44, 0.39, 0.22, 0.55, 0.20])
    if size != 5:
        photo = mixed = np.ones(size) * 0.8

    def matrix(x):
        return np.column_stack((x, np.sqrt(1 - x**2))).astype("f4")

    return SimpleNamespace(
        products=[
            {"title": f"Item {i}", "image_url": "https://example.org/photo"} for i in range(size)
        ],
        queries=[{"text": "BLUE COAT", "language": "en"}],
        query_vectors=np.array([[1, 0]], dtype="f4"),
        dimension=2,
        vectors={"image": matrix(photo), "mixed": matrix(mixed)},
    )


class LiveTest(unittest.TestCase):
    def test_saved_query_uses_production_ranking(self):
        data = store()
        encoder = Mock()
        engine = LiveSearch(data, encoder)
        result = engine.search(" blue coat ")
        expected = rank(data.vectors["image"][:, 0], data.vectors["mixed"][:, 0])
        self.assertEqual(result["selected"], expected.k)
        self.assertEqual(
            [p["title"] for p in result["products"]], [f"Item {i}" for i in expected.selected]
        )
        self.assertEqual(result["products"][-1]["photo_rank"], 4)
        self.assertEqual(result["products"][-1]["joint_rank"], 1)
        self.assertEqual(result["boundary"][3]["title"], "Item 2")
        self.assertFalse(result["products"][0]["image"])
        self.assertEqual(result["source"], "saved")
        encoder.assert_not_called()

    def test_full_selection_pages_without_extra_calls(self):
        encoder = Mock(return_value=[7, 0])
        engine = LiveSearch(store(PAGE_SIZE + 3), encoder, limit=1)
        first = engine.search("赤いコート")
        tail = engine.search("赤いコート", PAGE_SIZE)
        self.assertEqual(first["source"], "live")
        self.assertEqual(tail["source"], "cached")
        self.assertEqual(first["selected"], PAGE_SIZE + 3)
        self.assertEqual(
            [p["rank"] for p in first["products"] + tail["products"]], list(range(1, PAGE_SIZE + 4))
        )
        self.assertEqual(len(tail["boundary"]), 4)
        with self.assertRaises(LiveError) as error:
            engine.search("more")
        self.assertEqual(error.exception.status, 429)
        engine.search("blue coat")
        encoder.assert_called_once_with("赤いコート")

    def test_reject_bad_input_and_failed_embeddings(self):
        encoder = Mock(return_value=[np.nan, 0])
        engine = LiveSearch(store(), encoder)
        for value in ["   ", False, None, "x" * 257]:
            with self.assertRaises(LiveError):
                engine.search(value)
        for offset in [-1, True, "2", 500]:
            with self.assertRaises(LiveError):
                engine.search("coat", offset)
        encoder.assert_not_called()
        with self.assertRaises(LiveError):
            engine.search("new")
        self.assertFalse(engine.cache)
        with self.assertRaises(LiveError):
            LiveSearch(store()).search("unknown")
        for vector in [[0, 0], [0, 1, 2], "invalid"]:
            with self.assertRaises(LiveError):
                normalise(vector, 2)

    @patch("smartcut.live.build_opener")
    def test_only_query_text_goes_to_encoder(self, opener):
        op = opener.return_value.open
        op.return_value = io.BytesIO(b'{"embedding":{"values":[1,2]}}')
        self.assertEqual(embed("black hat", "test-key"), [1, 2])
        request = op.call_args.args[0]
        self.assertEqual(json.loads(request.data), {"content": {"parts": [{"text": "black hat"}]}})
        self.assertNotIn("test-key", request.full_url)
        op.side_effect = HTTPError("https://example.org", 403, "test-key", {}, None)
        with self.assertRaises(LiveError) as error:
            embed("black hat", "test-key")
        self.assertNotIn("test-key", str(error.exception))

    def test_local_session_and_origin(self):
        encoder = Mock(return_value=[1, 0])
        server, url = server_for(LiveSearch(store(), encoder), 0)
        self.assertEqual(server.server_address[0], "127.0.0.1")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        def request(path, headers=None, body=None):
            with self.subTest(path=path):
                client = HTTPConnection(*server.server_address, timeout=3)
                try:
                    client.request("GET" if body is None else "POST", path, body, headers or {})
                    resp = client.getresponse()
                    return resp.status, resp.getheader("Set-Cookie"), resp.read()
                finally:
                    client.close()

        self.assertEqual(request("/api/status")[0], 401)
        self.assertEqual(request("/api/search", body="{}")[0], 401)
        status, cookie, _ = request("/?" + url.split("?", 1)[1])
        self.assertEqual(status, 303)
        self.assertIn("HttpOnly", cookie)
        headers = {"Cookie": cookie.split(";")[0], "Content-Type": "application/json"}
        for path in ("/", "/live.css", "/live.js", "/api/status"):
            self.assertEqual(request(path, headers)[0], 200)
        self.assertEqual(request("/products.json", headers)[0], 404)
        self.assertEqual(request("/api/status", dict(headers, Host="example.org"))[0], 401)
        body = '{"text":"test search"}'
        external = dict(headers, Origin="https://example.org")
        self.assertEqual(request("/api/search", external, body)[0], 403)
        encoder.assert_not_called()
        status, _, data = request("/api/search", headers, body)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data)["selected"], 3)
        encoder.assert_called_once_with("test search")
