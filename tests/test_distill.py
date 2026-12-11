import json, os, tempfile, threading, unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

os.environ["C2L_HOME"] = tempfile.mkdtemp()

from cloud2local import config, distill, ingest  # noqa: E402
from cloud2local.importers import Document  # noqa: E402


class Distill(unittest.TestCase):
    def test_parse_tolerates_fences_and_junk(self):
        r = 'Sure!\n```json\n{"cards":[{"title":"T","text":"Бэкапы на HDD /backup.","tags":["a"],"questions":["где бэкапы?"]},{"text":""},"x"]}\n```'
        cs = distill.parse_cards(r)
        self.assertEqual(len(cs), 1); self.assertEqual(cs[0]["questions"], ["где бэкапы?"])
        self.assertEqual(distill.parse_cards('{"cards": []}'), [])
        for broken in ("not json", '{"cards": [{"title": "a", "text": "b"}, {"ti', '{"answer": 1}', None):
            with self.subTest(reply=broken), self.assertRaises(ValueError):
                distill.parse_cards(broken)

    def test_secret_in_reply_drops_card(self):
        r = json.dumps({"cards": [{"title": "k", "text": "ключ sk-abcdefghijklmnopqrstuv"}, {"title": "ok", "text": "fine fact"}]})
        self.assertEqual([c["title"] for c in distill.parse_cards(r)], ["ok"])
        key = "sk-abcdefghijklmnopqrstuv"
        card = {"title": "ok", "text": "fine fact", "tags": [key, "a"], "questions": [f"что за {key}?", "что?"]}
        got, = distill.parse_cards(json.dumps({"cards": [card, card | {"title": key}]}))
        self.assertEqual((got["tags"], got["questions"]), (["a"], ["что?"]))

    def test_broken_reply_is_asked_again_and_keeps_old_cards(self):
        doc = Document("claude:cut", "T", "**User:** какой порт?\n\n**Assistant:** порт 2222", "2026-12-01", [], "chat")
        good, cut = '{"cards": [{"title": "t", "text": "Порт 2222."}]}', '{"cards": [{"title": "t", "te'
        replies = iter([cut, good])
        distill.write_cards(doc, distill.distill_document(doc, lambda m: next(replies)))
        self.addCleanup(ingest.forget, doc.source)
        with self.assertRaises(ValueError):
            distill.write_cards(doc, distill.distill_document(doc, lambda m: cut))
        self.assertTrue(list(config.CARDS_DIR.glob("distill_claude_cut*.jsonl")))

    def test_redirect_does_not_get_the_key(self):
        seen = []

        class Target(BaseHTTPRequestHandler):
            def do_GET(self):
                seen.append(self.headers.get("Authorization"))
                body = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()
                self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

            def log_message(self, *a):
                pass

        class Redirect(Target):
            def do_POST(self):
                seen.append(self.headers.get("Authorization"))
                self.send_response(302); self.send_header("Location", f"http://localhost:{target.server_port}/"); self.end_headers()

        target, first = HTTPServer(("127.0.0.1", 0), Target), HTTPServer(("127.0.0.1", 0), Redirect)
        for server in (target, first):
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self.addCleanup(server.server_close); self.addCleanup(server.shutdown)
        with mock.patch.dict(config.SETTINGS, distill_url=f"http://127.0.0.1:{first.server_port}", distill_model="m"), \
                mock.patch.dict(os.environ, C2L_LLM_KEY="fixture-key"):
            self.assertEqual(distill.call_llm([]), "ok")
        self.assertEqual(seen, ["Bearer fixture-key", None])

    def test_text_is_redacted_before_it_reaches_the_model(self):
        seen = []
        def fake(msgs):
            seen.append(msgs[1]["content"]); return json.dumps({"cards": [{"title": "t", "text": "Решение: порт 2222."}]})
        doc = Document("claude:s", "T", "**User:** token=abcdefgh12345678 какой порт?\n\n**Assistant:** порт 2222", "2026-12-01", ["claude"], "chat")
        cards = distill.distill_document(doc, fake)
        self.assertNotIn("abcdefgh12345678", seen[0])
        self.assertEqual(len(cards), 1); self.assertIn("distilled", cards[0]["tags"])
        self.assertEqual(distill.write_cards(doc, cards), 1)
        self.assertEqual(distill.write_cards(doc, []), 0)  # idempotent: removes the file


if __name__ == "__main__":
    unittest.main()


class Cli(unittest.TestCase):
    def test_import_distill_flag(self):
        import io, contextlib
        from pathlib import Path
        from unittest import mock
        from cloud2local import cli
        d = Path(tempfile.mkdtemp())
        (d / "s.jsonl").write_text("\n".join(json.dumps(r) for r in [
            {"type": "user", "timestamp": "2026-12-01T10:00:00Z", "message": {"content": "какой порт у gitea?"}},
            {"type": "assistant", "message": {"content": "У gitea порт 2222 для ssh."}}]))
        reply = json.dumps({"cards": [{"title": "gitea", "text": "Gitea ssh слушает порт 2222."}]})
        with mock.patch.object(distill, "call_llm", lambda m: reply), contextlib.redirect_stdout(io.StringIO()) as out:
            with mock.patch("sys.argv", ["c2l", "import", "claude", str(d), "--distill", "--limit", "1"]):
                cli.main()
        self.assertIn("1 documents -> 1 cards", out.getvalue())
        self.assertTrue(list(config.CARDS_DIR.glob("distill_claude_s*.jsonl")))
