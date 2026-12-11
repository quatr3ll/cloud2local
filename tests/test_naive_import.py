import json, os, subprocess, sys, tempfile, time, unittest
from pathlib import Path

from cloud2local.importers import claude, codex
from eval.naive_import import iter_documents


ROOT = Path(__file__).resolve().parents[1]


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("invalid json\n" + "\n".join(map(json.dumps, rows)), encoding="utf-8")


class NaiveImport(unittest.TestCase):
    def test_claude_text_blocks_sidechains_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            session = path / "project" / "session.jsonl"
            write_rows(session, [
                {"type": "user", "timestamp": "2026-01-01", "message": {"content": "<system-reminder>context"}},
                {"type": "assistant", "timestamp": "2026-01-02", "message": {"content": [
                    {"type": "thinking", "thinking": "internal plan"},
                    {"type": "tool_use", "name": "Bash", "input": {"command": "ls"}},
                ]}},
                {"type": "user", "message": {"content": [
                    {"type": "tool_result", "content": "first result"},
                    {"type": "tool_result", "content": [
                        {"type": "text", "text": "second result"},
                        {"type": "image", "source": {"type": "base64", "data": "encoded-image"}},
                    ]},
                ]}},
                {"type": "system", "content": "<command-name>/status</command-name>"},
                {"type": "user", "timestamp": "2026-01-03", "message": {"content": "ordinary dialogue"}},
                {"type": "ai-title", "aiTitle": "Session title"},
            ])
            sidechain = session.with_suffix("") / "subagents" / "agent-side.jsonl"
            write_rows(sidechain, [{"type": "assistant", "isSidechain": True, "message": {"content": "sidechain text"}}])
            docs = {doc.source: doc for doc in iter_documents("claude", path)}
            dialogue, = claude.iter_documents(path)
            doc = docs[dialogue.source]
            self.assertEqual((doc.title, doc.date, doc.tags, doc.kind),
                             (dialogue.title, dialogue.date, dialogue.tags, "chat"))
            self.assertEqual(dialogue.text, "**User:** ordinary dialogue")
            for snippet in ('**Tool call (Bash):** {"command": "ls"}', "**Thinking:** internal plan",
                            "**Tool result:** first result", "**Tool result:** second result\n[image]",
                            "**User:** <system-reminder>context", "**System:** <command-name>/status"):
                self.assertIn(snippet, doc.text)
            self.assertNotIn("encoded-image", doc.text)
            self.assertIn("sidechain text", docs["claude:agent-side"].text)
            os.utime(session, (1, 1))
            self.assertEqual([doc.source for doc in iter_documents("claude", path, time.time() - 60)],
                             ["claude:agent-side"])

    def test_codex_tool_calls_results_and_source_fallbacks(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rollout-fixture.jsonl"
            payloads = [
                {"type": "message", "role": "user", "content": [
                    {"type": "input_text", "text": "<environment_context>fixture"},
                    {"type": "input_text", "text": "question"},
                    {"type": "input_image", "image_url": "data:image/png;base64,encoded-image"},
                ]},
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "reasoning summary"}]},
                {"type": "function_call", "name": "shell", "arguments": '{"cmd":"pwd"}'},
                {"type": "function_call_output", "output": "working directory"},
                {"type": "custom_tool_call", "name": "apply_patch", "input": "patch body"},
                {"type": "custom_tool_call_output", "output": [{"type": "input_text", "text": "patch result"}]},
            ]
            for meta, source in (({"id": "primary", "session_id": "secondary"}, "primary"),
                                 ({"session_id": "secondary"}, "secondary"), ({}, path.stem)):
                with self.subTest(source=source):
                    write_rows(path, [{"type": "session_meta", "payload": meta}] + [
                        {"type": "response_item", "timestamp": "2026-02-01", "payload": p} for p in payloads])
                    doc, = iter_documents("codex", path.parent)
                    dialogue, = codex.iter_documents(path)
                    self.assertEqual(doc.source, f"codex:{source}")
                    self.assertEqual((doc.source, doc.title, doc.date), (dialogue.source, dialogue.title, dialogue.date))
                    self.assertEqual(dialogue.text, "**User:** question")
                    for snippet in ("<environment_context>fixture", "[image]", "**Thinking:** reasoning summary",
                                    '**Tool call (shell):** {"cmd":"pwd"}', "**Tool result:** working directory",
                                    "**Tool call (apply_patch):** patch body", "**Tool result:** patch result"):
                        self.assertIn(snippet, doc.text)
                    self.assertNotIn("encoded-image", doc.text)

    def test_cli_writes_redacted_cards_to_c2l_home(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            secret = "sk-fixture0123456789abcdefgh"
            write_rows(root / "sessions" / "session.jsonl", [
                {"type": "assistant", "message": {"content": [
                    {"type": "tool_use", "name": "shell", "input": {"command": f"echo {secret}"}},
                ]}},
            ])
            home = root / "home"
            env = os.environ | {"C2L_HOME": str(home), "C2L_CONFIG": str(root / "config.toml")}
            result = subprocess.run([sys.executable, str(ROOT / "eval" / "naive_import.py"), "claude",
                                     str(root / "sessions"), "--chunk-tokens", "80"],
                                    env=env, check=True, capture_output=True, text=True)
            path, = (home / "cards").glob("*.jsonl")
            (card,) = map(json.loads, path.read_text().splitlines())
            self.assertIn("1 documents -> 1 cards", result.stdout)
            self.assertIn("(1 secrets redacted)", result.stdout)
            self.assertIn("[REDACTED:token]", card["text"])
            self.assertNotIn(secret, card["text"])
