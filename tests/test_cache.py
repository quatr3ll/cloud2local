import json, os, tempfile, unittest
from pathlib import Path
from unittest import mock

# До импорта config: тесты не должны читать настоящие настройки или трогать данные.
os.environ["C2L_HOME"] = tempfile.mkdtemp()
os.environ["C2L_CONFIG"] = str(Path(os.environ["C2L_HOME"]) / "config.toml")
import numpy as np

from cloud2local import config, embed, store


def _fake(texts):
    v = np.array([[float(len(t)), 1.0, 0.5] for t in texts], dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


class VectorCache(unittest.TestCase):
    def setUp(self):
        d = Path(tempfile.mkdtemp())
        (d / "cards").mkdir()
        self.d = d
        self.p = [mock.patch.object(config, "CARDS_DIR", d / "cards"), mock.patch.object(config, "DB", d / "index.sqlite"),
                  mock.patch.object(embed, "_embed", side_effect=_fake), mock.patch.object(embed, "_sig", "model-a|" + config.DOC_PREFIX),
                  mock.patch.dict(config.SETTINGS, {"backend": "llama"})]  # умолчание теперь none
        for m in self.p:
            m.start()
        self.write([("a", "Один", "первый текст"), ("b", "Два", "второй текст")])

    def tearDown(self):
        for m in self.p:
            m.stop()

    def write(self, rows):
        (self.d / "cards" / "x.jsonl").write_text("\n".join(json.dumps({"id": i, "title": t, "text": x}, ensure_ascii=False) for i, t, x in rows))

    def test_second_build_reuses_everything(self):
        r1 = store.build(); self.assertEqual((r1["embedded"], r1["reused"]), (2, 0))
        r2 = store.build(); self.assertEqual((r2["embedded"], r2["reused"]), (0, 2))

    def test_only_changed_card_is_recomputed(self):
        store.build()
        self.write([("a", "Один", "первый текст"), ("b", "Два", "другой текст")])
        r = store.build(); self.assertEqual((r["embedded"], r["reused"]), (1, 1))

    def test_same_vectors_as_fresh_build(self):
        store.build(); first = store._cached_vectors()
        store.build(); self.assertEqual(first, store._cached_vectors())

    def test_model_change_invalidates_all(self):
        store.build()
        with mock.patch.object(embed, "_sig", "model-b|" + config.DOC_PREFIX):
            r = store.build()
        self.assertEqual((r["embedded"], r["reused"]), (2, 0))

    def test_old_index_without_key_column(self):
        import sqlite3
        con = sqlite3.connect(config.DB); con.execute("CREATE TABLE vecs(card TEXT, kind TEXT, idx INTEGER, vec BLOB)"); con.commit(); con.close()
        r = store.build(); self.assertEqual(r["embedded"], 2)


if __name__ == "__main__":
    unittest.main()
