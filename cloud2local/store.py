"""Index: SQLite (cards + FTS5) and vectors. A card's vectors = its text plus each of its optional questions (kind 't' / 'q').

Card schema (jsonl, one per line). Required: id, title, text. Optional: source, date, status, evidence, tags, keywords, questions.
"""
import hashlib, json, os, sqlite3, tempfile
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from . import config, embed

DEFAULTS = {"source": "", "date": "", "status": "unknown", "evidence": "", "tags": [], "keywords": [], "questions": []}


def load_cards() -> list[dict]:
    cards, seen = [], set()
    for f in sorted(config.CARDS_DIR.glob("*.jsonl")):
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            c = DEFAULTS | json.loads(line)
            if c["id"] in seen:
                continue
            seen.add(c["id"])
            cards.append(c)
    return cards


def _key(title: str, text: str, signature: str) -> str:
    return hashlib.sha1(f"{signature}\0{title}\0{text}".encode()).hexdigest()


def read_meta(con) -> dict:
    if not con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta'").fetchone():
        return {}
    return dict(con.execute("SELECT key, value FROM meta"))


def _cached_vectors() -> dict[str, bytes]:
    """Read cached vectors keyed by document embedding signature and content."""
    try:
        with closing(sqlite3.connect(config.DB.absolute().as_uri() + "?mode=ro", uri=True)) as con:
            return dict(con.execute("SELECT key, vec FROM vecs WHERE key IS NOT NULL"))
    except sqlite3.Error:
        return {}


def _vectors(docs, signature, reembed):
    if not docs:
        return [], 0
    cache = {} if reembed else _cached_vectors()
    keys = [_key(t, x, signature) for t, x in docs]
    unique = {key: doc for key, doc in zip(keys, docs)}
    todo = {k: doc for k, doc in unique.items() if k not in cache}
    if todo:
        fresh = embed.embed_docs(list(todo.values())).astype(np.float16)
        cache.update(zip(todo, map(bytes, fresh)))
    sizes = {len(cache[k]) for k in unique}
    if (len(sizes) != 1 or 0 in sizes or any(s % 2 for s in sizes)) and not reembed:
        return _vectors(docs, signature, reembed=True)
    if len(sizes) != 1 or 0 in sizes:
        raise RuntimeError("inconsistent embedding dimensions during build")
    return [(cache[k], k) for k in keys], len(todo)


def _write_index(con, cards, reembed) -> dict:
    con.executescript("""
      CREATE TABLE cards(id TEXT PRIMARY KEY, title TEXT, text TEXT, source TEXT, date TEXT, status TEXT,
                         evidence TEXT, tags TEXT, keywords TEXT, questions TEXT);
      CREATE VIRTUAL TABLE fts USING fts5(id UNINDEXED, title, text, keywords, questions, tags,
                                           tokenize="unicode61 remove_diacritics 2 tokenchars '-_'");
      CREATE TABLE vecs(card TEXT, kind TEXT, idx INTEGER, vec BLOB, key TEXT);
      CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
    """)
    docs, owners = [], []
    def j(v):
        return json.dumps(v, ensure_ascii=False)

    for c in cards:
        con.execute("INSERT INTO cards VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (c["id"], c["title"], c["text"], c["source"], c["date"], c["status"], c["evidence"],
                     j(c["tags"]), j(c["keywords"]), j(c["questions"])))
        con.execute("INSERT INTO fts VALUES(?,?,?,?,?,?)",
                    (c["id"], c["title"], c["text"], " ".join(c["keywords"]), " ".join(c["questions"]), " ".join(c["tags"])))
        if config.SETTINGS["backend"] != "none":
            docs.append((c["title"], c["text"]))
            owners.append((c["id"], "t", 0))
            for i, q in enumerate(c["questions"]):
                docs.append((c["title"], q))
                owners.append((c["id"], "q", i))
    meta = embed.index_metadata()
    vectors, embedded = _vectors(docs, meta["signature"], reembed)
    con.executemany("INSERT INTO vecs VALUES(?,?,?,?,?)", ((*o, *v) for o, v in zip(owners, vectors)))
    meta["vector_dimension"] = len(vectors[0][0]) // 2 if vectors else 0
    meta["built_at"] = datetime.now(timezone.utc).isoformat()
    con.executemany("INSERT INTO meta VALUES(?,?)", meta.items())
    con.commit()
    return {"cards": len(cards), "vectors": len(vectors), "embedded": embedded, "reused": len(vectors) - embedded}


def build(reembed=False) -> dict:
    cards = load_cards()
    config.DB.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=config.DB.parent, suffix=".sqlite.tmp", delete=False) as f:
        tmp = Path(f.name)
    try:
        with closing(sqlite3.connect(tmp)) as con:
            stats = _write_index(con, cards, reembed)
        os.replace(tmp, config.DB)
        return stats
    finally:
        tmp.unlink(missing_ok=True)
