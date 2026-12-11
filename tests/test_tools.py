import json, os, tempfile, time, unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("C2L_HOME", tempfile.mkdtemp())

from cloud2local import config, ingest, search, store
from cloud2local.importers import claude, codex, tools
from cloud2local.redact import mask_opaque, redact


def use(i, name, **arguments):
    return {"type": "assistant", "timestamp": "2026-12-01T10:00:00Z",
            "message": {"content": [{"type": "text", "text": "Checking."}, {"type": "tool_use", "id": i, "name": name, "input": arguments}]}}


def result(i, content, **extra):
    return {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": i, "content": content, **extra}]}}


class ToolImport(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def write(self, name, rows):
        (self.root / name).write_text("\n".join(json.dumps(r) for r in rows))

    def test_claude_commands(self):
        self.write("s.jsonl", [
            use("1", "Bash", command="ls /srv", description="List the share"), result("1", [{"type": "text", "text": "photos\n\nmusic"}]),
            use("2", "Bash", command="cat big.log"), result("2", "x" * (tools.MAX_RESULT + 1)),
            use("3", "Bash", command="y" * (tools.MAX_CALL + 1)), result("3", "ok"),
            use("4", "Bash", command="false"), result("4", "failed", is_error=True),
            use("5", "Write", file_path="/etc/a.conf", content="port = 81"), result("5", "File created"),
            use("6", "Read", file_path="/etc/a.conf"), result("6", "port = 81"),
            use("7", "Bash", command="cat app/.env"), result("7", "PLAIN secret-value"),
            use("8", "Write", file_path="app/.env", content="NAME=value"), result("8", "ok"),
            use("9", "Edit", file_path="app/.env.local", new_string="NAME=value"), result("9", "ok"),
            use("10", "Bash", command="cat > app/.env <<E\nNAME=value\nE"), result("10", ""),
            use("11", "Bash", command="ls app/.env 2>/dev/null"), result("11", "app/.env"),
        ])
        doc, = claude.iter_documents(self.root, tools=True)
        self.assertEqual(doc.tools, ["List the share\n$ ls /srv\n→ photos\nmusic", "$ cat big.log",
                                     "Write /etc/a.conf\nport = 81", "$ cat app/.env", "$ ls app/.env 2>/dev/null"])
        plain, = claude.iter_documents(self.root)
        self.assertEqual((plain.tools, plain.text), ([], doc.text))

    def test_codex_commands(self):
        def item(**payload):
            return {"type": "response_item", "payload": payload}
        output = json.dumps({"exit_code": 0, "output": "port 8894"})
        self.write("rollout-1.jsonl", [
            item(type="message", role="user", content=[{"type": "input_text", "text": "Which port?"}]),
            item(type="custom_tool_call", call_id="a", name="exec", input='text(await tools.exec_command({cmd: "ss -tln"}))'),
            item(type="custom_tool_call_output", call_id="a", output=[
                {"type": "input_text", "text": "Script completed\nWall time 0.2 seconds\nOutput:\n"}, {"type": "input_text", "text": output}]),
            item(type="custom_tool_call", call_id="b", name="exec", input="text(await tools.apply_patch(`x`))"),
            item(type="custom_tool_call_output", call_id="b", output="{}"),
        ])
        doc, = codex.iter_documents(self.root, tools=True)
        self.assertEqual(doc.tools, ['$ text(await tools.exec_command({cmd: "ss -tln"}))\n→ port 8894'])

    def test_separate_cards_and_result_share(self):
        doc = claude.Document("claude:x", "Session", "**User:** Where do the nightly backups of the server go, remind me please?",
                              tools=[f"$ backups --list volume{i}\n→ the backups of volume{i} are stored on the disk number {i}" + " word" * 220
                                     for i in range(6)], kind="chat")
        with patch.object(config, "CARDS_DIR", self.root / "cards"), patch.object(config, "DB", self.root / "i.sqlite"), \
                patch.dict(config.SETTINGS, backend="none"):
            ingest.write_document(doc)
            cards = store.load_cards()
            store.build()
            index = search.Index()
            self.addCleanup(index.con.close)
            found = index.search("where are the backups?", 5)
        self.assertEqual([c["tags"] for c in cards if "#t" not in c["id"]], [[]])
        self.assertTrue(all(c["tags"] == ["tool"] for c in cards if "#t" in c["id"]))
        self.assertEqual(sum("#t" in cid for cid in found), 3)


class Secrets(unittest.TestCase):
    def test_names_inside_longer_names(self):
        for text in ("GATEWAY_TOKEN=abc123def456", '{"password": "abc123def456"}', '{\\"api_key\\": \\"abc123def456\\"}',
                     "accessToken: 'abc123def456'", "пароль: abc123def456", "x --password abc123def456", "curl -u admin:abc123def456 x",
                     "Authorization: Basic abc123def456", "vless://abc12345-1111-2222@10.0.0.1:443?type=tcp#home",
                     "`vmess://abc123def456==`", 'password="abc123 two words"', "--password 'abc123 two words'", '--token "abc123def456"',
                     '{\\"password\\": \\"abc123 two words\\"}', "export RESTIC_KEY=abc123def456", 'C2L_LLM_KEY="abc123def456"'):
            with self.subTest(text=text):
                clean, n = redact(text)
                self.assertEqual(n, 1)
                self.assertNotIn("abc123", clean)
                self.assertNotIn("words", clean)

    def test_not_secrets(self):
        for text in ("пароль: хранится в сейфе", "TOKEN=$GATEWAY_TOKEN", "token: <your-token>", "max_tokens: 350000",
                     "docker run -u 1000:1000 x", "--token-file /etc/foo", "vless://<uuid>@host", "wss://localhost:8080/ws",
                     "SSH_KEY=~/.ssh/id_x", "PASSWORD_FILE=/run/secrets/db", "passage: 'search query'", 'api_key_env = "OPENAI_API_KEY"', 'password: "хранится в сейфе"', '--token "$GATEWAY_TOKEN"'):
            with self.subTest(text=text):
                self.assertEqual(redact(text), (text, 0))

    def test_long_runs_are_fast(self):
        start = time.monotonic()
        for unit in ("-", "a-", "--a", "pass_", "aPass", "password ", "_", "A_", "password='"):
            redact(unit * (32000 // len(unit)))
        self.assertLess(time.monotonic() - start, 5)

    def test_opaque_strings(self):
        text = "/home/user/LongNameDir2026/abc 0123456789abcdef0123456789abcdef ghQmZx81Lk29sPq0TtVvWwXyZz012345=="
        self.assertEqual(mask_opaque(text), "/home/user/LongNameDir2026/abc […] […]")


class Words(unittest.TestCase):
    def test_stop_words(self):
        self.assertEqual(search.fts_query("Где у меня лежит конфиг?"), '"конфиг"*')
        self.assertEqual(search.fts_query("что где"), '"что"* OR "где"*')


if __name__ == "__main__":
    unittest.main()
