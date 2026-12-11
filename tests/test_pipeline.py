import json, os, tempfile, unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

_TMP = tempfile.mkdtemp()
os.environ["C2L_HOME"] = _TMP

from cloud2local import cli, config, ingest, store  # noqa: E402
from cloud2local.chunk import chunk_markdown, est_tokens  # noqa: E402
from cloud2local.importers import claude, markdown  # noqa: E402
from cloud2local.redact import redact  # noqa: E402


class Chunking(unittest.TestCase):
    def test_headings_become_titles_and_budget_holds(self):
        text = "# A\n\nintro\n\n## B\n\n" + "\n\n".join(f"Sentence number {i}. " * 20 for i in range(12))
        cs = chunk_markdown(text, budget=120, base_title="doc")
        self.assertTrue(all(est_tokens(c.text) <= 120 for c in cs))
        self.assertEqual(cs[0].title, "doc > A")
        self.assertTrue(any(c.title == "doc > A > B" for c in cs))

    def test_giant_line_is_cut(self):
        cs = chunk_markdown("x" * 5000, budget=100)
        self.assertTrue(all(est_tokens(c.text) <= 100 for c in cs) and len(cs) > 1)

    def test_fence_hash_is_not_heading(self):
        cs = chunk_markdown("# T\n\n```\n# not heading\n```\n")
        self.assertEqual(len(cs), 1)


class Redaction(unittest.TestCase):
    def test_secrets(self):
        s = "password=hunter2hunter2 key sk-abcdefghijklmnopqrstuv ghp_" + "a" * 30 + " https://u:pw123456@host/x Bearer abcdefghijklmnop1234"
        out, n = redact(s)
        self.assertGreaterEqual(n, 4)
        for leak in ("hunter2hunter2", "sk-abcdef", "pw123456", "abcdefghijklmnop1234"):
            self.assertNotIn(leak, out)

    def test_plain_text_untouched(self):
        self.assertEqual(redact("порт gitea 2222, пароль в Vaultwarden")[1], 0)


class Import(unittest.TestCase):
    def test_claude_session_to_cards_and_search(self):
        d = Path(_TMP) / "src" / "proj"; d.mkdir(parents=True)
        rows = [{"type": "ai-title", "aiTitle": "Backups"},
                {"type": "user", "timestamp": "2026-12-01T10:00:00Z", "message": {"content": "где бэкапы? token=abcdefgh12345678"}},
                {"type": "assistant", "message": {"content": [{"type": "thinking", "thinking": "x"},
                    {"type": "text", "text": "Бэкапы лежат на HDD в /backup."}, {"type": "tool_use", "name": "Bash"}]}},
                {"type": "user", "message": {"content": "<system-reminder>skip</system-reminder>"}}]
        (d / "s1.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
        docs = list(claude.iter_documents(Path(_TMP) / "src"))
        self.assertEqual(len(docs), 1)
        self.assertNotIn("thinking", docs[0].text); self.assertNotIn("skip", docs[0].text)
        n, hits = ingest.write_document(docs[0])
        self.assertEqual((n >= 1, hits), (True, 1))
        text = (next(config.CARDS_DIR.glob("claude_s1*.jsonl"))).read_text()
        self.assertNotIn("abcdefgh12345678", text)
        self.assertEqual(len(store.load_cards()), n)

    def test_markdown_import_idempotent(self):
        p = Path(_TMP) / "note.md"; p.write_text("# Title\n\nA note long enough to be worth remembering: the backups live on the HDD under /backup.\n")
        for _ in range(2):
            for d in markdown.iter_documents(p):
                ingest.write_document(d)
        self.assertEqual(len([c for c in store.load_cards() if c["source"] == f"md:{os.path.realpath(p)}"]), 1)

    def test_secrets_in_titles_tags_and_sources(self):
        key = "sk-abcdefghijklmnopqrstuv"
        doc = claude.Document(f"md:/x/{key}.md", f"fix {key}", "A note long enough to be worth remembering, about the backups.", tags=[key])
        with tempfile.TemporaryDirectory() as tmp, patch.object(config, "CARDS_DIR", Path(tmp)):
            self.assertEqual(ingest.write_document(doc)[0], 1)
            file, = Path(tmp).iterdir()
            self.assertNotIn(key, file.read_text())

    def test_same_names_in_different_folders(self):
        self.assertNotEqual(ingest.card_file("md:a/b_c.md"), ingest.card_file("md:a_b/c.md"))
        self.assertLess(len(os.fsencode(ingest.card_file("md:/" + "папка/" * 100).name)), 240)
        with tempfile.TemporaryDirectory() as tmp, patch.object(config, "CARDS_DIR", Path(tmp) / "cards"):
            for folder in ("work", "home"):
                note = Path(tmp) / folder / "docs/README.md"
                note.parent.mkdir(parents=True)
                note.write_text(f"---\nupdated: 2020-01-01\ntype: note\n---\nThe {folder} server keeps its backups on the big disk, every night at three.")
            for doc in markdown.iter_documents(Path(tmp)):
                self.assertEqual(doc.date, "2020-01-01")
                ingest.write_document(doc)
            self.assertEqual(len({c["source"] for c in store.load_cards()}), 2)

    def test_merged_observation_and_excluded_source_are_removed(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(config, "CARDS_DIR", Path(tmp) / "cards"):
            note = Path(tmp) / "notes/Observations/port.md"
            note.parent.mkdir(parents=True)

            def run(status, *flags):
                note.write_text(f"---\nstatus: {status}\n---\nThe server listens on another port than the note says, checked today.")
                with patch("sys.argv", ["c2l", "import", "markdown", str(note.parent.parent), *flags]), redirect_stdout(StringIO()):
                    cli.main()
                return len(store.load_cards())

            self.assertEqual([run("pending"), run("merged"), run("pending"), run("pending", "--exclude", ""), run("pending", "--exclude", "port.md")],
                             [1, 0, 1, 1, 0])

    def test_interrupted_write_keeps_old_cards(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(config, "CARDS_DIR", Path(tmp)):
            ingest.save_cards("claude:s", [{"id": "1"}])
            with self.assertRaises(TypeError):
                ingest.save_cards("claude:s", [{"id": "2"}, {"id": object()}])
            file, = Path(tmp).iterdir()
            self.assertEqual(json.loads(file.read_text()), {"id": "1"})

    def test_chunk_budget_must_be_positive(self):
        for value in ("0", "-1", "x"):
            with patch("sys.argv", ["c2l", "import", "claude", _TMP, "--chunk-tokens", value]), redirect_stderr(StringIO()), \
                    self.assertRaises(SystemExit):
                cli.main()
        with self.assertRaises(ValueError):
            chunk_markdown("text", -1)

    def test_import_no_filter_keeps_noise_and_duplicates_and_redacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "notes"
            src.mkdir()
            for name in ("a.md", "b.md"):
                (src / name).write_text("password=example123456\n")
            args = ["c2l", "import", "markdown", str(src), "--chunk-tokens", "150"]
            with patch.object(config, "CARDS_DIR", Path(tmp) / "cards"):
                default = StringIO()
                with patch("sys.argv", args), redirect_stdout(default):
                    cli.main()
                self.assertIn("too-little-text=2", default.getvalue())
                self.assertEqual(store.load_cards(), [])
                raw = StringIO()
                with patch("sys.argv", args + ["--no-filter"]), redirect_stdout(raw):
                    cli.main()
                self.assertIn("dropped/merged: duplicate=0", raw.getvalue())
                self.assertIn("too-little-text=0", raw.getvalue())
                self.assertIn("(2 secrets redacted)", raw.getvalue())
                self.assertEqual([c["text"] for c in store.load_cards()], ["password=[REDACTED:assignment]"] * 2)


if __name__ == "__main__":
    unittest.main()


class Quality(unittest.TestCase):
    def test_reasons(self):
        from cloud2local import quality
        self.assertEqual(quality.reason("Sources:\n" + "\n".join(f"- [t{i}](https://example.com/a/b/c/{i}/long/path)" for i in range(6))), "link-list")
        self.assertEqual(quality.reason("ok"), "too-little-text")
        self.assertEqual(quality.reason("\n".join("0x%04x 00 11 22 33 44 55" % i for i in range(20)) + " abc"), "too-little-text")
        self.assertIsNone(quality.reason("Бэкапы лежат на HDD в каталоге /backup, копируются по ночам скриптом rsync."))

    def test_merge_and_dedupe(self):
        from cloud2local import quality
        from cloud2local.chunk import Chunk
        cs = [Chunk("t", "Первая достаточно длинная мысль про бэкапы на жёстком диске. " * 4), Chunk("t", "Короткое продолжение про rsync по ночам и ещё немного слов.")]
        stats = {}
        self.assertEqual(len(quality.clean(cs, 350, stats)), 1); self.assertEqual(stats["merged"], 1)
        doc = claude.Document("dup:1", "T", "Одна и та же достаточно длинная мысль про бэкапы на жёстком диске, повторяется. " * 3)
        seen, st = set(), {}
        self.assertGreaterEqual(ingest.write_document(doc, None, st, seen)[0], 1)
        doc.source = "dup:2"
        self.assertEqual(ingest.write_document(doc, None, st, seen)[0], 0); self.assertGreaterEqual(st["duplicate"], 1)

    def test_no_midword_cut(self):
        cs = chunk_markdown("слово " * 2000, budget=100)
        self.assertTrue(all(c.text.startswith("слово") and c.text.endswith("слово") for c in cs))
