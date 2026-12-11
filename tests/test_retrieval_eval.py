import json, os, subprocess, sys, tempfile, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from gen_questions import document_split, filter_question, overlap, parse_response, sample_cards
from retrieval_eval import (
    ROOT, Question, Rank, classify_origins, load_questions, metrics, paired_bootstrap, prepare_index, rank_cards,
    report, source_spec,
)


class GenerateQuestions(unittest.TestCase):
    def test_parse_fenced_json_and_validate_fields(self):
        content = 'Here is the result:\n```json\n{"natural":"  Which port is used? ", "paraphrase":"Where do clients connect?", "answer":"2222"}\n```'
        self.assertEqual(parse_response(content)["natural"], "Which port is used?")
        for invalid in ("text", '{"answer":2222}', '{"answer":'):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse_response(invalid)

    def test_filter_and_overlap(self):
        text = "Backup workers connect to the server on port 2222; archives go in /srv/backup."
        cases = [
            ("Where does the backup worker connect?", "2222", "natural", None),
            ("Where does the backup worker connect?", "2222", "paraphrase", "high-overlap"),
            ("Which TCP destination do jobs use?", "2222", "paraphrase", None),
            ("Does the worker use port 2222?", "2222", "natural", "answer-in-question"),
            ("Which port is configured here?", "3333", "natural", "answer-not-in-card"),
            ("Which port?", "2222", "natural", "short-question"),
            ("Which value does the note specify?", "2", "natural", "invalid-answer"),
            ("Where do the archives go?", "/SRV/BACKUP", "natural", None),
        ]
        for q, a, kind, expected in cases:
            with self.subTest(q=q, a=a, kind=kind):
                self.assertEqual(filter_question(q, a, text, kind)[0], expected)
        self.assertEqual(overlap("Резервные архивы чего?", "РЕЗЕРВНЫХ архивов"), 2 / 3)
        self.assertEqual(overlap("2 or 3?", text), 0)

    def test_sample_by_document_and_prefer_factual_cards(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "cards").mkdir()
            cards = [
                {"id": "a1", "source": "a", "text": "ordinary " * 25},
                {"id": "a2", "source": "a", "text": "port 2222 " * 18},
                {"id": "b1", "source": "b", "text": "port 2222 " * 18},
                {"id": "c1", "source": "c", "text": "ordinary " * 15},
                {"id": "c2", "source": "c", "text": "ordinary " * 15},
            ]
            (home / "cards" / "sample.jsonl").write_text("\n".join(map(json.dumps, cards)))
            self.assertEqual(sample_cards(home, 50, 1), [("a", cards[1])])
        self.assertEqual(document_split("a", 0.5, set()), "test")
        self.assertEqual(document_split("a", 0.6, set()), "dev")
        self.assertEqual(document_split("a", 0.0, {"a"}), "dev")


class RetrievalEval(unittest.TestCase):
    def test_source_spec(self):
        self.assertEqual(source_spec("notes"), ("markdown", "notes"))
        self.assertEqual(source_spec("codex:"), ("codex", ""))
        self.assertEqual(source_spec("claude:/s/p"), ("claude", "/s/p"))
        self.assertEqual(source_spec("C:/notes"), ("markdown", "C:/notes"))

    def test_load_mixed_tsv_and_skip_live(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "questions.tsv"
            path.write_text("# id\tquestion\texpected\n\n"
                            "L1\tWhich port?\t2222\n"
                            "L2\tWhat is running?\tLIVE:server:status\n"
                            "G1n\tWhere are the backups?\t/srv/backup\ttest\tnatural\tmd:notes/backup.md\t0.2\n")
            self.assertEqual(load_questions(path), [
                Question("L1", "Which port?", "2222", "dev"),
                Question("G1n", "Where are the backups?", "/srv/backup", "test", "natural", "md:notes/backup.md", 0.2),
            ])
            self.assertEqual(load_questions(path, "test")[0].split, "test")

    def test_first_ranks_and_metrics(self):
        known = Question("G1n", "Where are backups?", "/srv/backup", "test", "natural", "notes")
        legacy = Question("L1", "Where are backups?", "/srv/backup", "test")
        miss = Question("G2n", "Where are logs?", "/srv/log", "test", "natural", "notes")
        cards = [{"text": "/SRV/BACKUP", "source": "other"}, {"text": "no match", "source": "notes"},
                 {"text": "/srv/backup", "source": "notes"}]
        self.assertEqual(rank_cards(known, iter(cards)), Rank(1, 3))
        self.assertEqual(rank_cards(legacy, iter(cards[1:])), Rank(2, None))
        results = [(known, Rank(1, 3)), (legacy, Rank(2, None)), (miss, rank_cards(miss, iter(cards)))]
        self.assertEqual(metrics(results), {"n": 3, "r1": 1 / 3, "rk": 2 / 3, "mrr": 0.5,
                                            "strict_rk": 0.5, "strict_n": 2})
        self.assertEqual(metrics(results, 2)["strict_rk"], 0)

    def test_paired_bootstrap_is_deterministic(self):
        old = [False, True, False, True, True]
        new = [True, False, True, True, True]
        result = paired_bootstrap(new, old)
        self.assertEqual(paired_bootstrap(new, old), result)
        self.assertEqual((result["delta_pp"], result["wins"], result["losses"], result["ties"]), (20, 2, 1, 2))
        self.assertEqual(result["ci95_pp"], [-40, 80])
        self.assertEqual(paired_bootstrap(new, new)["ci95_pp"], [0, 0])

    def test_report_selects_on_dev_and_compares_at_matching_chunks(self):
        questions = [Question("L1", "Dev question", "2222", "dev"),
                     Question("G1p", "Test question", "2222", "test", "paraphrase", "notes")]
        miss, first, second = Rank(None, None), Rank(1, None), Rank(2, None)
        ranks = {
            ("cleaned", 350, "bm25"): [first, first], ("cleaned", 150, "bm25"): [first, miss],
            ("cleaned", 350, "hybrid"): [first, second], ("cleaned", 150, "hybrid"): [second, miss],
            ("raw", 350, "hybrid"): [miss, miss], ("raw", 150, "hybrid"): [first, first],
        }
        output = report(questions, {}, ranks, 5)
        self.assertIn("Hybrid stays the default (+100.00 pp)", output)
        self.assertIn("| hybrid | 350 | 0.0% | 100.0% |", output)
        self.assertIn("| G1p | paraphrase | Test question | 2222 | — | 2 |", output)

    def test_origins_match_casefolded_text_and_source(self):
        questions = [Question("a", "Question", "STRASSE", "test", doc_id="claude:a"),
                     Question("b", "Question", "STRASSE", "test", doc_id="claude:b"),
                     Question("c", "Question", "STRASSE", "test")]
        cards = [{"text": "The answer is Straße.", "source": "claude:a"}]
        self.assertEqual(classify_origins(questions, iter(cards)), ["dialogue", "tools-only", "dialogue"])

    def test_naive_report_uses_each_corpus_dev_selection(self):
        questions = [Question("dev", "Dev", "answer", "dev"), Question("d", "Dialogue", "answer", "test"),
                     Question("t", "Tools", "answer", "test")]
        first, miss = Rank(1, None), Rank(None, None)
        ranks = {("naive", 150, "bm25"): [miss, first, miss], ("naive", 350, "bm25"): [first, miss, first],
                 ("cleaned", 150, "bm25"): [first, first, miss], ("cleaned", 350, "bm25"): [miss, miss, first]}
        corpora = {key[:2]: dict(cards=20 if key[0] == "naive" else 10, build_seconds=2.0, reused=False)
                   for key in ranks}
        output = report(questions, corpora, ranks, 5, ["dialogue", "dialogue", "tools-only"])
        self.assertIn("## Naive vs c2l", output)
        self.assertIn("| bm25 | overall | 2 | 50.0% | 50.0% |", output)
        self.assertIn("| bm25 | dialogue | 1 | 0.0% | 100.0% |", output)
        self.assertIn("| bm25 | tools-only | 1 | 100.0% | 0.0% |", output)
        self.assertIn("| bm25 | 1 | +100.00 | [+100.00, +100.00] |", output)
        self.assertIn("| bm25 | 350 | 20 | 2.00 | 150 | 10 | 2.00 | 2.00× |", output)

    def test_naive_matrix_cli_reports_origins_and_compares_single_chunk(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sessions = root / "sessions"
            sessions.mkdir()
            (sessions / "session.jsonl").write_text("\n".join(map(json.dumps, [
                {"type": "user", "message": {"content": "The backup server endpoint is archivehost on the local network."}},
                {"type": "assistant", "message": {"content": [
                    {"type": "tool_result", "content": "The inventory server endpoint is inventoryhost."},
                ]}},
            ])))
            (sessions / "short.jsonl").write_text(json.dumps(
                {"type": "user", "message": {"content": "tinyhost"}}))
            notes = root / "notes"
            notes.mkdir()
            (notes / "sample.md").write_text("miniword")
            questions = root / "questions.tsv"
            questions.write_text(
                "d\tFind archivehost\tarchivehost\ttest\tnatural\tclaude:session\t0.2\n"
                "t\tFind inventoryhost\tinventoryhost\ttest\tnatural\tclaude:session\t0.2\n"
                "r\tFind tinyhost\ttinyhost\ttest\tnatural\tclaude:short\t0.2\n")
            cfg = root / "config.toml"
            cfg.write_text('[embed]\nbackend = "none"\n')
            work, output = root / "work", root / "report.md"
            result = subprocess.run(
                [sys.executable, str(ROOT / "eval" / "retrieval_eval.py"), "--sources", f"claude:{sessions}",
                 str(notes), "--questions", str(questions), "--states", "raw,cleaned,naive", "--chunks", "150",
                 "--modes", "bm25", "--k", "1", "--work", str(work), "--out", str(output)],
                env=os.environ | {"C2L_CONFIG": str(cfg)}, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            data = json.loads(output.with_suffix(".json").read_text())
            self.assertEqual([q["origin"] for q in data["questions"]], ["dialogue", "tools-only", "dialogue"])
            self.assertTrue(list((work / "naive-150" / "cards").glob("md_*.jsonl")))
            self.assertIn("| bm25 | tools-only | 1 | 100.0% | 0.0% |", output.read_text())

    def test_naive_rejects_unsupported_harnesses(self):
        for kind in ("gemini", "opencode"):
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, f"naive state does not support {kind}"):
                prepare_index(Path("unused"), "naive", 150, [f"{kind}:"], False)


if __name__ == "__main__":
    unittest.main()
