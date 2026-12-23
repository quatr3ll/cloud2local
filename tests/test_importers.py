import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from cloud2local.importers import claude, codex, gemini, opencode


class Importers(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def write_jsonl(self, path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(json.dumps(row) for row in rows) + "\n{", encoding="utf-8")

    def assert_chat(self, docs, source, body, date="2026-12-01"):
        self.assertEqual(len(docs), 1)
        doc = docs[0]
        self.assertEqual((doc.source, doc.kind, doc.date, doc.text), (source, "chat", date, body))
        self.assertTrue(doc.title)
        self.assertIn(source.split(":")[0], doc.tags)

    def test_codex_rollout(self):
        file = self.root / "2026/12/01/rollout-example.jsonl"

        def message(role, *parts):
            return {"type": "response_item", "payload": {
                "type": "message", "role": role, "content": list(parts),
            }}

        self.write_jsonl(file, [
            {"type": "session_meta", "payload": {"id": "c1", "timestamp": "2026-12-01T10:00:00Z"}},
            message("developer", {"type": "input_text", "text": "Hidden directives"}),
            message("user", {"type": "input_text", "text": "# AGENTS.md instructions\nHidden"},
                    {"type": "input_text", "text": "<environment_context>Hidden</environment_context>"}),
            message("user", {"type": "input_text", "text": "Where is the map?"},
                    {"type": "input_image", "image_url": "ignored"}),
            {"type": "event_msg", "payload": {"type": "user_message", "message": "Duplicate"}},
            {"type": "response_item", "payload": {"type": "reasoning", "text": "Hidden"}},
            {"type": "response_item", "payload": {"type": "function_call_output", "output": "Hidden"}},
            message("assistant", {"type": "output_text", "text": "In the drawer."}),
        ])
        self.assert_chat(list(codex.iter_documents(self.root)), "codex:c1",
                         "**User:** Where is the map?\n\n**Assistant:** In the drawer.")
        self.assertEqual(list(codex.iter_documents(self.root, file.stat().st_mtime + 1)), [])

    def test_opencode_current(self):
        file = self.root / "opencode #current.db"
        created = 1796119200000
        recent = created + 86400000
        with sqlite3.connect(file) as db:
            db.executescript("""
                CREATE TABLE session_v2 (id TEXT, title TEXT, time_created INTEGER, time_updated INTEGER);
                CREATE TABLE session_message (
                    id TEXT, session_id TEXT, type TEXT, seq INTEGER, time_updated INTEGER, data TEXT
                );
            """)
            db.executemany("INSERT INTO session_v2 VALUES (?, ?, ?, ?)", [
                ("o1", "Atlas", created, created), ("o2", "Old", created, created),
            ])
            rows = [
                ("m1", "o1", "assistant", 3, recent, {"content": [
                    {"type": "reasoning", "text": "Hidden"},
                    {"type": "tool", "text": "Hidden"},
                    {"type": "text", "text": "On the shelf."},
                    {"type": "text", "text": "Beside the globe."},
                ]}),
                ("m2", "o1", "user", 1, created, {"text": "Where is the atlas?"}),
                ("m3", "o1", "system", 2, recent, {"text": "Hidden"}),
                ("m4", "o2", "user", 1, created, {"text": "Old prompt"}),
            ]
            db.executemany("INSERT INTO session_message VALUES (?, ?, ?, ?, ?, ?)",
                           [(*row[:-1], json.dumps(row[-1])) for row in rows])
        before = file.read_bytes()
        docs = list(opencode.iter_documents(file, recent / 1000))
        self.assert_chat(docs, "opencode:o1",
                         "**User:** Where is the atlas?\n\n**Assistant:** On the shelf.\nBeside the globe.")
        self.assertEqual(docs[0].title, "Atlas")
        self.assertEqual(list(opencode.iter_documents(file, recent / 1000 + 1)), [])
        self.assertEqual(file.read_bytes(), before)

    def test_opencode_legacy(self):
        file = self.root / "opencode.db"
        created = 1796119200000
        with sqlite3.connect(file) as db:
            db.executescript("""
                CREATE TABLE session (id TEXT, title TEXT, time_created INTEGER, time_updated INTEGER);
                CREATE TABLE message (
                    id TEXT, session_id TEXT, time_created INTEGER, time_updated INTEGER, data TEXT
                );
                CREATE TABLE part (id TEXT, session_id TEXT, message_id TEXT, time_created INTEGER, data TEXT);
            """)
            db.execute("INSERT INTO session VALUES (?, ?, ?, ?)", ("o1", "Atlas", created, created))
            for index, role in enumerate(("user", "assistant")):
                db.execute("INSERT INTO message VALUES (?, ?, ?, ?, ?)",
                           (str(index), "o1", created + index, created, json.dumps({"role": role})))
            for index, (message, part) in enumerate([
                ("1", {"type": "text", "text": "In the reading room."}),
                ("0", {"type": "text", "text": "Where are the maps?"}),
                ("1", {"type": "tool", "text": "Hidden"}),
                ("0", {"type": "text", "synthetic": True, "text": "Hidden"}),
            ]):
                db.execute("INSERT INTO part VALUES (?, ?, ?, ?, ?)",
                           (str(index), "o1", message, created + index, json.dumps(part)))
        self.assert_chat(list(opencode.iter_documents(file)), "opencode:o1",
                         "**User:** Where are the maps?\n\n**Assistant:** In the reading room.")

    def test_gemini_cli_snapshot(self):
        file = self.root / "tmp/demo/chats/session-example.json"
        file.parent.mkdir(parents=True)
        file.write_text(json.dumps({
            "sessionId": "g1", "startTime": "2026-12-01T10:00:00Z", "messages": [
                {"type": "user", "content": [{"text": "What's for lunch?"}]},
                {"type": "info", "content": "Hidden"},
                {"type": "gemini", "content": [{"text": "Hidden", "thought": True},
                                              {"text": "Hidden", "functionResponse": {}},
                                              {"text": "Soup."}],
                 "thoughts": [{"description": "Hidden"}], "toolCalls": [{"result": "Hidden"}]},
                {"type": "gemini", "content": "And bread."},
            ],
        }), encoding="utf-8")
        self.assert_chat(list(gemini.iter_documents(self.root)), "gemini:g1",
                         "**User:** What's for lunch?\n\n**Assistant:** Soup.\n\n**Assistant:** And bread.")
        self.assertEqual(list(gemini.iter_documents(self.root, file.stat().st_mtime + 1)), [])

    def test_antigravity_transcript(self):
        logs = self.root / "antigravity-cli/brain/a1/.system_generated/logs"
        file = logs / "transcript.jsonl"
        self.write_jsonl(file, [
            {"type": "USER_INPUT", "source": "USER_EXPLICIT", "content": "What's the forecast?",
             "created_at": "2026-12-01T10:00:00Z"},
            {"type": "USER_INPUT", "source": "SYSTEM", "content": "Hidden"},
            {"type": "GENERIC", "source": "MODEL", "content": "Hidden"},
            {"type": "PLANNER_RESPONSE", "source": "MODEL", "content": "Cloudy.", "thinking": "Hidden"},
        ])
        self.write_jsonl(logs / "transcript_full.jsonl", [
            {"type": "PLANNER_RESPONSE", "source": "MODEL", "content": "Duplicate transcript"},
        ])
        docs = list(gemini.iter_documents(self.root))
        self.assert_chat(docs, "gemini:a1", "**User:** What's the forecast?\n\n**Assistant:** Cloudy.")
        self.assertIn("antigravity", docs[0].tags)

    def test_claude_single_file_and_dir(self):
        file = self.root / "proj/preview.jsonl"
        self.write_jsonl(file, [
            {"type": "user", "timestamp": "2026-12-01T10:00:00Z", "message": {"content": "Why did we move the preview server?"}},
            {"type": "assistant", "message": {"content": "We moved preview to port 4317."}},
        ])
        expected = "**User:** Why did we move the preview server?\n\n**Assistant:** We moved preview to port 4317."
        self.assert_chat(list(claude.iter_documents(file)), "claude:preview", expected)
        self.assert_chat(list(claude.iter_documents(file.parent)), "claude:preview", expected)
        self.assertEqual(list(claude.iter_documents(file, file.stat().st_mtime + 1)), [])
