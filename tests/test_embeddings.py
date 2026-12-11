import contextlib, hashlib, io, json, os, sqlite3, tempfile, threading, unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from urllib.error import URLError

import numpy as np

os.environ["C2L_HOME"] = tempfile.mkdtemp()
os.environ["C2L_CONFIG"] = str(Path(os.environ["C2L_HOME"]) / "config.toml")

from cloud2local import cli, config, embed, search, store
from cloud2local.presets import PRESETS
from cloud2local.search import Index


class Settings(unittest.TestCase):
    def test_precedence_and_config_path(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "config.toml"
            path.write_text('home = "file-home"\n[embed]\nport = 9000\nbatch = 8\n[index]\nchunk_tokens = 200\n')
            with mock.patch.dict(os.environ, {"C2L_CONFIG": str(path)}):
                self.assertEqual(config.config_path(), path)
            values, sources = config.resolve(config.read_config(path), {"C2L_HOME": "env-home", "C2L_CHUNK_TOKENS": "180"})
        self.assertEqual({k: values[k] for k in ("home", "chunk_tokens", "port", "batch", "ctx")},
                         {"home": "env-home", "chunk_tokens": 180, "port": 9000, "batch": 8, "ctx": 2048})
        self.assertEqual([sources[k] for k in ("home", "port", "ctx")], ["env (C2L_HOME)", "config", "default"])

    def test_presets_and_empty_override(self):
        data = {"embed": {"preset": "e5", "query_prefix": "custom: "}}
        values, sources = config.resolve(data, {"C2L_DOC_PREFIX": ""})
        self.assertEqual((values["doc_prefix"], values["query_prefix"]), ("", "custom: "))
        self.assertEqual(sources["doc_prefix"], "env (C2L_DOC_PREFIX)")
        for preset, (doc, query, _) in PRESETS.items():
            with self.subTest(preset=preset):
                values, _ = config.resolve({"embed": {"preset": preset}}, {})
                self.assertEqual((values["doc_prefix"], values["query_prefix"]), (doc, query))

    def test_default_backend(self):
        for data, env, expected in (({}, {}, "none"),
                                    ({"embed": {"model": "~/m.gguf"}}, {}, "llama"),
                                    ({}, {"C2L_MODEL": "~/m.gguf"}, "llama"),
                                    ({}, {"C2L_EMBED_URL": "http://127.0.0.1:1"}, "openai"),
                                    ({"embed": {"backend": "llama"}}, {}, "llama")):
            with self.subTest(data=data, env=env):
                self.assertEqual(config.resolve(data, env)[0]["backend"], expected)

    def test_note_language_precedence(self):
        for data, env, expected in (({}, {}, ("en", "default")),
                                    ({"notes": {"lang": "ru"}}, {}, ("ru", "config")),
                                    ({"notes": {"lang": "ru"}}, {"C2L_NOTES_LANG": "en"}, ("en", "env (C2L_NOTES_LANG)"))):
            values, sources = config.resolve(data, env)
            self.assertEqual((values["notes_lang"], sources["notes_lang"]), expected)
        with self.assertRaisesRegex(ValueError, "notes.lang"):
            config.resolve({"notes": {"lang": "fr"}}, {})

    def test_distill_settings(self):
        values, sources = config.resolve({"distill": {"url": "https://example.test/v1", "model": "file-model",
                                                     "api_key_env": "TEST_DISTILL_KEY", "window": 1250}},
                                         {"C2L_LLM_MODEL": "env-model", "C2L_LLM_KEY": ""})
        self.assertEqual(values["distill_model"], "env-model")
        self.assertEqual(values["distill_window"], 1250)
        self.assertEqual(sources["distill_key"], "env (C2L_LLM_KEY)")


class StubHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, code, payload):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(payload).encode())

    def do_GET(self):
        self.server.requests.append((self.path, None, self.headers.get("Authorization")))
        if self.path == "/v1/models":
            self.send(200, {"data": [{"id": self.server.model}]})
        else:
            self.send(404, {"error": "no health endpoint"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        auth = self.headers.get("Authorization")
        self.server.requests.append((self.path, body, auth))
        if self.path != "/v1/embeddings" or body.get("model") != self.server.model:
            self.send(400, {"error": "unknown embedding model", "authorization": auth})
            return
        self.send(200, {"data": [{"index": i, "embedding": [3, 4] if i % 2 == 0 else [5, 0]}
                                 for i in reversed(range(len(body["input"])))]})


class PipeConnection:
    """Socket interface used by HTTPConnection and BaseHTTPRequestHandler."""

    def __init__(self, read_fd, write_fd):
        self.reader = os.fdopen(read_fd, "rb")
        self.writer = os.fdopen(write_fd, "wb")

    def makefile(self, mode, buffering=-1):
        return os.fdopen(os.dup(self.reader.fileno()), mode, buffering)

    def sendall(self, data):
        self.writer.write(data)
        self.writer.flush()

    def setsockopt(self, *args):
        pass

    def close(self):
        self.writer.close()
        self.reader.close()


class OpenAI(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.dict(os.environ, {"no_proxy": "127.0.0.1", "C2L_TEST_EMBED_KEY": "stub-key"}))
        try:
            self.server = HTTPServer(("127.0.0.1", 0), StubHandler)
        except PermissionError:
            # Exercise the same HTTP handler and client without binding a socket.
            self.server = SimpleNamespace()
            self.url = "http://127.0.0.1"

            def connect(address, timeout=None, source_address=None):
                self.assertEqual(address, ("127.0.0.1", 80))
                req_read, req_write = os.pipe()
                resp_read, resp_write = os.pipe()
                client = PipeConnection(resp_read, req_write)
                accepted = PipeConnection(req_read, resp_write)

                def serve():
                    with contextlib.closing(accepted):
                        StubHandler(accepted, address, self.server)

                thread = threading.Thread(target=serve, daemon=True)
                thread.start()
                self.addCleanup(thread.join, 10)
                return client

            self.enterContext(mock.patch("socket.create_connection", side_effect=connect))
        else:
            self.url = f"http://127.0.0.1:{self.server.server_port}"
            thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
            thread.start()
            self.addCleanup(self.server.server_close)
            self.addCleanup(thread.join)
            self.addCleanup(self.server.shutdown)
        self.server.model = "repo/embedding-model"
        self.server.requests = []

    def client(self, url_suffix="", **overrides):
        table = {"backend": "openai", "url": self.url + url_suffix, "model": self.server.model,
                 "api_key_env": "C2L_TEST_EMBED_KEY", "batch": 2} | overrides
        return embed.Client(config.resolve({"embed": table}, {})[0])

    def test_body_bearer_batch_order_and_both_url_formats(self):
        for suffix in ("", "/v1/"):
            with self.subTest(suffix=suffix):
                self.server.requests.clear()
                vectors = self.client(suffix).embed(["first", "second", "third"])
                np.testing.assert_allclose(vectors, [[0.6, 0.8], [1, 0], [0.6, 0.8]])
                self.assertEqual(self.server.requests, [
                    ("/v1/embeddings", {"model": self.server.model, "input": ["first", "second"]}, "Bearer stub-key"),
                    ("/v1/embeddings", {"model": self.server.model, "input": ["third"]}, "Bearer stub-key"),
                ])

    def test_4xx_has_url_status_and_excerpt(self):
        with self.assertRaises(RuntimeError) as error:
            embed.probe(self.client(model="wrong"))
        message = str(error.exception)
        self.assertIn(self.url + "/v1/embeddings", message)
        self.assertIn("HTTP 400", message)
        self.assertIn("unknown embedding model", message)
        self.assertNotIn("stub-key", message)

    def test_legacy_url_preserves_cache_key(self):
        self.server.model = "/models/embeddinggemma-300M-Q8_0.gguf"
        values, _ = config.resolve({}, {"C2L_EMBED_URL": self.url})
        client = embed.Client(values)
        doc_prefix = PRESETS["embeddinggemma"][0]
        self.assertEqual(client.backend, "openai")
        self.assertEqual(values["doc_prefix"], doc_prefix)
        with mock.patch.object(embed, "_client", client), mock.patch.object(config, "DOC_PREFIX", doc_prefix):
            old_key = hashlib.sha1(f"embeddinggemma-300M-Q8_0.gguf|{doc_prefix}\0T\0X".encode()).hexdigest()
            self.assertEqual(store._key("T", "X", embed.signature()), old_key)
            client.embed(["T"])
        self.assertEqual([r[0] for r in self.server.requests], ["/v1/models", "/v1/embeddings"])
        self.assertEqual(self.server.requests[-1][1]["model"], self.server.model)
        self.assertIsNone(self.server.requests[-1][2])

    def test_local_index_uses_vectors_on_legacy_remote_with_same_basename(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            cards = root / "cards"
            cards.mkdir()
            (cards / "example.jsonl").write_text(json.dumps({"id": "a", "title": "Atlas", "text": "Stored maps."}))
            values, _ = config.resolve({"embed": {"model": "/desktop/models/test.gguf"}}, {})
            local = embed.Client(values)
            self.server.model = "/container/models/test.gguf"
            remote = embed.Client(config.resolve({}, {"C2L_EMBED_URL": self.url})[0])

            with mock.patch.multiple(config, CARDS_DIR=cards, DB=root / "index.sqlite",
                                     DOC_PREFIX=values["doc_prefix"], QUERY_PREFIX=values["query_prefix"]), \
                    mock.patch.dict(config.SETTINGS, {"backend": "llama"}):
                with mock.patch.object(embed, "_client", local), \
                        mock.patch.object(embed, "_embed", return_value=np.array([[0.6, 0.8]])):
                    store.build()
                with mock.patch.object(embed, "_client", remote):
                    ix = Index()
                    with contextlib.closing(ix.con):
                        self.assertEqual(ix.meta["signature"], embed.signature())
                        self.assertEqual(ix.search("cartography"), ["a"])
                        self.assertEqual(ix.vector_status(), "on")
                    with mock.patch.object(embed, "embed_docs", side_effect=AssertionError("cache should match")):
                        self.assertEqual(store.build()["reused"], 1)
        self.assertIn("/v1/embeddings", [r[0] for r in self.server.requests])

    def test_url_backend_and_batch_do_not_change_signature(self):
        explicit = self.client(model="repo/portable.gguf")
        moved = self.client(model="other/portable.gguf", url="http://different.invalid/v1", batch=9)
        local = embed.Client(config.resolve({"embed": {"model": "/desktop/portable.gguf", "ctx": 8192}}, {})[0])
        for client in (explicit, moved, local):
            with mock.patch.object(embed, "_client", client):
                self.assertEqual(embed.signature(), "portable.gguf|" + config.DOC_PREFIX)

    def test_setup_probes_before_writing_and_protects_existing_file(self):
        with tempfile.TemporaryDirectory() as root, mock.patch.dict(os.environ, {"C2L_TEST_EMBED_KEY": "stub-key"}, clear=True):
            path = Path(root) / "config.toml"
            args = ["c2l", "setup", "--yes", "--backend", "openai", "--model", self.server.model, "--url", self.url,
                    "--preset", "e5", "--api-key-env", "C2L_TEST_EMBED_KEY", "--doc-prefix", ""]
            with mock.patch.object(config, "CONFIG_PATH", path), mock.patch("sys.argv", args), \
                    contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
                cli.main()
                self.assertIn("2 dimensions", out.getvalue())
                self.assertIn(str(path), out.getvalue())
                with path.open("a") as f:
                    f.write('\n[notes]\nlang = "ru"\n\n[memory.work]\ndescription = "Work \\"projects\\"."\nresults = 15\n')
                before = path.read_bytes()
                with self.assertRaises(SystemExit) as error:
                    cli.main()
                self.assertEqual(error.exception.code, 1)
                self.assertEqual(path.read_bytes(), before)
                args.append("--force")
                cli.main()
            saved = config.read_config(path)
            self.assertEqual(saved["notes"], {"lang": "ru"})
            self.assertEqual(saved["memory"], {"work": {"description": 'Work "projects".', "results": 15}})
            table = saved["embed"]
            self.assertEqual(table["api_key_env"], "C2L_TEST_EMBED_KEY")
            self.assertEqual(table["doc_prefix"], "")
            self.assertNotIn("stub-key", path.read_text())


class IndexModes(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        cards = root / "cards"
        cards.mkdir()
        (cards / "example.jsonl").write_text(json.dumps({"id": "a", "title": "Atlas", "text": "The maps are on the shelf."}))
        self.enterContext(mock.patch.multiple(config, CARDS_DIR=cards, DB=root / "index.sqlite"))

    def settings(self, backend):
        values, _ = config.resolve({"embed": {"backend": backend}}, {})
        self.enterContext(mock.patch.object(config, "SETTINGS", values))
        self.enterContext(mock.patch.object(embed, "_client", embed.Client(values)))

    def index(self):
        ix = Index()
        self.addCleanup(ix.con.close)
        return ix

    def test_none_build_and_search_use_no_embedding_client(self):
        self.settings("none")
        with mock.patch.object(embed, "_embed", side_effect=AssertionError("embeddings disabled")):
            self.assertEqual(store.build(), {"cards": 1, "vectors": 0, "embedded": 0, "reused": 0})
            ix = self.index()
            self.assertEqual(ix.meta["backend"], "none")
            self.assertEqual(ix.meta["vector_dimension"], "0")
            for mode in ("dense", "bm25", "hybrid"):
                self.assertEqual(ix.search("maps", mode=mode), ["a"])
            for mode in ("dense", "hybrid"):
                with self.assertRaisesRegex(search.VectorSearchError, "embedding backend is none"):
                    ix.search("maps", mode=mode, allow_fallback=False)

    def test_empty_vector_index_uses_bm25(self):
        self.settings("llama")
        (config.CARDS_DIR / "example.jsonl").unlink()
        with mock.patch.object(embed, "_embed", side_effect=AssertionError("no cards to embed")):
            self.assertEqual(store.build()["vectors"], 0)
            self.assertEqual(self.index().search("maps"), [])

    def test_doctor_only_reports_mcp_token_presence(self):
        self.settings("none")
        store.build()
        sources = config.resolve({"embed": {"backend": "none"}}, {})[1]
        with mock.patch.object(config, "SOURCES", sources), \
                mock.patch.dict(os.environ, {"C2L_MCP_TOKEN": "stub-mcp-token"}), \
                mock.patch("sys.argv", ["c2l", "doctor"]), contextlib.redirect_stdout(io.StringIO()) as out:
            with self.assertRaises(SystemExit) as result:
                cli.main()
        self.assertEqual(result.exception.code, 0)
        self.assertIn("MCP token present: yes", out.getvalue())
        self.assertNotIn("stub-mcp-token", out.getvalue())
        self.assertIn("Index: 1 cards, 0 vectors", out.getvalue())

    def vector_build(self):
        self.settings("llama")
        with mock.patch.object(embed, "_embed", return_value=np.array([[1.0, 0.0]])):
            store.build()
        return self.index()

    def test_signature_mismatch_falls_back_once_and_dense_raises(self):
        ix = self.vector_build()
        with mock.patch.object(config, "DOC_PREFIX", "changed: "), \
                mock.patch.object(embed, "_embed", side_effect=AssertionError("wrong embedding space")), \
                mock.patch.object(search, "_warned", False), contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(ix.search("maps", mode="bm25"), ["a"])
            self.assertEqual(ix.search("maps"), ["a"])
            self.assertEqual(self.index().search("maps"), ["a"])
            self.assertEqual(err.getvalue().count("Using BM25"), 1)
            self.assertIn("signature differs", err.getvalue())
            self.assertIn("off: embedding signature differs", ix.vector_status())
            with self.assertRaisesRegex(RuntimeError, r"signature differs.*c2l build"):
                ix.search("maps", mode="dense")
            with self.assertRaisesRegex(search.VectorSearchError, "signature differs"):
                ix.search("maps", mode="hybrid", allow_fallback=False)

    def test_query_prefix_changes_warn_but_leave_vectors_available(self):
        ix = self.vector_build()
        with mock.patch.object(config, "QUERY_PREFIX", "changed: "), \
                mock.patch.object(embed, "_embed", return_value=np.array([[1.0, 0.0]])), \
                mock.patch.object(embed, "check_endpoint", return_value=(2, 0, None)), \
                contextlib.redirect_stdout(io.StringIO()) as out, mock.patch("sys.argv", ["c2l", "doctor"]):
            self.assertEqual(ix.search("maps", mode="dense"), ["a"])
            with self.assertRaises(SystemExit) as result:
                cli.main()
            self.assertEqual(result.exception.code, 0)
            self.assertIn("Vector search: on", out.getvalue())
            self.assertIn("Warning: query prefix differs", out.getvalue())
            self.assertEqual(store.build()["reused"], 1)
            updated = self.index()
            self.assertEqual(updated.meta["signature"], ix.meta["signature"])
            self.assertEqual(updated.meta["query_prefix"], "changed: ")

    def test_dimension_mismatch_falls_back_and_dense_raises(self):
        ix = self.vector_build()
        self.assertEqual(ix.meta["vector_dimension"], "2")
        self.assertTrue(ix.meta["built_at"])
        with mock.patch.object(embed, "_embed", return_value=np.array([[1.0, 0.0, 0.0]])), \
                mock.patch.object(search, "_warned", False), contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(ix.search("maps"), ["a"])
            self.assertIn("dimension mismatch", err.getvalue())
            with self.assertRaisesRegex(RuntimeError, r"dimension mismatch.*c2l build --reembed"):
                ix.search("maps", mode="dense")

    def test_unreachable_endpoint_leaves_mcp_search_available(self):
        from cloud2local import server
        ix = self.vector_build()
        with mock.patch.object(server, "ix", return_value=ix), \
                mock.patch.object(embed, "_embed", side_effect=RuntimeError("test endpoint is down")), \
                mock.patch.object(embed, "check_endpoint", return_value=(None, 0, "test endpoint is down")), \
                mock.patch.object(search, "_warned", False), contextlib.redirect_stderr(io.StringIO()) as err, \
                mock.patch("sys.argv", ["c2l", "doctor"]), contextlib.redirect_stdout(io.StringIO()) as out:
            found = server.memory_search("maps")
            self.assertEqual(len(found), 1)
            self.assertTrue(found[0].endswith("[id: a]"), found[0])
            status = server.memory_stats()["vector_search"]
            self.assertEqual(status, "off: embedding endpoint unavailable: test endpoint is down")
            self.assertIn(status, err.getvalue())
            with self.assertRaisesRegex(RuntimeError, "endpoint unavailable"):
                ix.search("maps", mode="dense")
            with self.assertRaises(SystemExit) as result:
                cli.main()
            self.assertEqual(result.exception.code, 1)
            self.assertIn(f"Vector search: {status}", out.getvalue())

    def test_legacy_endpoint_failure_is_not_reported_as_signature_mismatch(self):
        ix = self.vector_build()
        values, _ = config.resolve({}, {"C2L_EMBED_URL": "http://127.0.0.1:8080"})
        client = embed.Client(values)
        with mock.patch.object(embed, "_client", client), \
                mock.patch("urllib.request.urlopen", side_effect=URLError("test connection refused")), \
                mock.patch.object(search, "_warned", False), contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(ix.search("maps"), ["a"])
            self.assertIn("embedding endpoint unavailable", err.getvalue())
            self.assertIn("test connection refused", ix.vector_status())

    def test_old_db_without_meta(self):
        self.vector_build()
        with contextlib.closing(sqlite3.connect(config.DB)) as con:
            con.execute("DROP TABLE meta")
        ix = self.index()
        self.assertEqual(ix.meta, {})
        with mock.patch.object(embed, "_embed", return_value=np.array([[1.0, 0.0]])):
            self.assertEqual(ix.search("maps", mode="dense"), ["a"])
