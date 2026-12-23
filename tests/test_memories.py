import asyncio, importlib, io, json, os, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("C2L_HOME", tempfile.mkdtemp())

from cloud2local import cli, config


def card(cid, text):
    return json.dumps({"id": cid, "title": cid, "text": text}) + "\n"


class Memories(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.home = Path(directory.name)
        memories = config.read_memories({"memory": {"main": {"description": "Server notes."},
                                                    "sessions": {"description": "What was run before."}}})
        for name, value in {"HOME": self.home, "MEMORIES": memories, "CARDS_DIR": self.home / "cards", "DB": self.home / "index.sqlite"}.items():
            p = patch.object(config, name, value)
            p.start()
            self.addCleanup(p.stop)
        p = patch.dict(config.SETTINGS, backend="none")
        p.start()
        self.addCleanup(p.stop)

    def c2l(self, *args):
        with patch("sys.argv", ["c2l", *args]), open(os.devnull, "w") as out, patch("sys.stdout", out):
            cli.main()

    def test_search_before_build_says_what_to_run(self):
        for name, command in (("main", "c2l build"), ("sessions", "c2l --memory sessions build")):
            with patch("sys.stderr", io.StringIO()) as err, self.assertRaises(SystemExit) as error:
                self.c2l("--memory", name, "search", "port")
            self.assertEqual(error.exception.code, 1)
            self.assertIn(command, err.getvalue())

    def test_import_from_a_missing_folder_says_so_and_does_not_fail(self):
        with patch("sys.stderr", io.StringIO()) as err, patch("sys.stdout", io.StringIO()) as out, \
                patch("sys.argv", ["c2l", "import", "claude", str(self.home / "nothing")]):
            cli.main()
        self.assertIn("does not exist", err.getvalue())
        self.assertIn("No sessions found", out.getvalue())
        self.assertNotIn("Next: c2l", out.getvalue())

    def test_search_hints_for_empty_index_and_zero_matches(self):
        self.c2l("build")
        with patch("sys.stderr", io.StringIO()) as err, patch("sys.stdout", io.StringIO()) as out, \
                patch("sys.argv", ["c2l", "search", "port"]):
            cli.main()
        self.assertEqual(out.getvalue(), "")
        self.assertIn("index is empty", err.getvalue())

        cards = config.memory_home("main") / "cards"
        cards.mkdir(parents=True, exist_ok=True)
        (cards / "x.jsonl").write_text(card("c1", "preview server uses port 4317"))
        self.c2l("build")
        with patch("sys.stderr", io.StringIO()) as err, patch("sys.stdout", io.StringIO()) as out, \
                patch("sys.argv", ["c2l", "search", "nonexistentword"]):
            cli.main()
        self.assertEqual(out.getvalue(), "")
        self.assertIn("no matches", err.getvalue())

    def test_each_memory_has_its_own_index_and_tool(self):
        for name, text in (("main", "the port is 8080"), ("sessions", "ran a scan of the port range")):
            cards = config.memory_home(name) / "cards"
            cards.mkdir(parents=True)
            (cards / "x.jsonl").write_text(card(name, text))
            self.c2l("--memory", name, "build")
        self.assertTrue((self.home / "memories/sessions/index.sqlite").is_file())
        sys.modules.pop("cloud2local.server", None)
        server = importlib.import_module("cloud2local.server")
        self.addCleanup(lambda: [i.con.close() for i, _ in server._open.values()])
        self.addCleanup(sys.modules.pop, "cloud2local.server", None)
        tools = {t.name: t.description for t in asyncio.run(server.mcp.list_tools())}
        self.assertEqual(set(tools), {"memory_search", "sessions_search", "memory_get", "memory_stats"})
        self.assertIn("Server notes.", tools["memory_search"])
        self.assertIn("What was run before.", tools["sessions_search"])
        found = server.memory_search("port")
        self.assertEqual(len(found), 1)
        self.assertTrue(found[0].endswith("the port is 8080\n[id: main]"), found[0])
        found = asyncio.run(server.mcp.call_tool("sessions_search", {"query": "port"}))
        self.assertEqual([b.type for b in found], ["text"])  # plain text blocks, no duplicate structured copy
        self.assertIn("ran a scan", found[0].text)
        self.assertNotIn("unknown", found[0].text)
        self.assertEqual(server.memory_get("sessions")["id"], "sessions")
        self.assertEqual(server.memory_stats()["memories"]["sessions"]["cards"], 1)
        (self.home / "memories/sessions/index.sqlite").unlink()
        self.assertIn("c2l --memory sessions build", server.memory_stats()["memories"]["sessions"]["error"])

    def test_results_sets_the_default_number_of_cards(self):
        cards = config.memory_home("sessions") / "cards"
        cards.mkdir(parents=True)
        (cards / "x.jsonl").write_text("".join(card(f"c{n}", f"port {n}") for n in range(25)))
        self.c2l("--memory", "sessions", "build")
        for results, k, expected in ((8, None, 8), (8, 3, 3), (8, 99, 15), (20, None, 20)):
            with self.subTest(results=results, k=k), patch.object(config, "RESULTS", {"sessions": results}):
                sys.modules.pop("cloud2local.server", None)
                server = importlib.import_module("cloud2local.server")
                args = {"query": "port"} | ({"k": k} if k else {})
                found = asyncio.run(server.mcp.call_tool("sessions_search", args))
                self.assertEqual(len(server.ix("sessions").search("port", 99)), 25)
                self.assertEqual(len(found), expected)
                server.ix("sessions").con.close()
        sys.modules.pop("cloud2local.server", None)
        self.assertEqual(config.read_results({"memory": {"a": {"results": 9}, "b": {}}}), {"a": 9, "b": 5})

    def test_unknown_memory(self):
        with self.assertRaises(SystemExit), patch("sys.stderr", open(os.devnull, "w")):
            self.c2l("--memory", "nope", "build")

    def test_bad_config(self):
        self.assertEqual(config.read_memories({}), {"main": ""})
        for tables in ({"sessions": {}}, {"memory": {"description": "x"}}, {"Bad-name": {"description": "x"}},
                       {"a": {"description": "x", "path": "y"}}, {"main": {"results": 0}}, {"main": {"results": "5"}},
                       {"a": "x"}):
            with self.subTest(tables=tables), self.assertRaises(ValueError):
                config.read_memories({"memory": tables})


if __name__ == "__main__":
    unittest.main()
