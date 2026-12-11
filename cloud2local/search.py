"""Hybrid search combines the best vector match per card and FTS5 BM25 using RRF."""
import json, re, sqlite3, sys, time
from functools import cached_property
from pathlib import Path
from threading import Lock

import numpy as np
from . import config, embed, store

RRF_K = 60
RECENCY = 0.15       # max bonus for a card from today (a small nudge, not a re-rank)
RECENCY_DAYS = 14
OBSERVATION_BOOST = 1.3  # Pending observations can supersede an older note.
TOOL_SHARE = 0.6     # max share of results from imported commands (`--tools`), so they do not push the dialogue out
# Question words match almost every card and drown the words that matter.
STOP_WORDS = frozenset("""
а без бы был была были было быть в вам вас весь во вот все всё вы где да даже для до его ее её если есть еще ещё же за зачем
и из или им их к как какая какие какого какое какой какую ко когда кто куда ли лежит либо меня мне может мой мою моя мы на над надо
нам нас не него нее нет ни них но ну о об он она они оно от откуда по под при про с сам свой сейчас со так такой там то тоже
только тот ты у уже чем что чтобы это этот я
a an and are as at be by can do does for from how i in is it me my of on or that the there this to was what when where which
who why with you""".split())
_TOK = re.compile(r"[\w][\w\-]*", re.U)
_warn_lock = Lock()
_warned = False


class VectorSearchError(RuntimeError):
    """Vector search cannot run with the current index or embedding endpoint."""


def _warn_fallback(reason):
    global _warned
    with _warn_lock:
        if not _warned:
            print(f"Warning: vector search off: {reason}. Using BM25.", file=sys.stderr)
            _warned = True


def _stem(w: str) -> str:
    # Stem Russian words approximately by dropping the ending for prefix search.
    return w[:-2] if len(w) > 6 and re.search(r"[а-яё]", w) else w


def fts_query(q: str) -> str | None:
    toks = [t for t in _TOK.findall(q.lower()) if len(t) > 1]
    toks = [t for t in toks if t not in STOP_WORDS] or toks
    return " OR ".join(f'"{_stem(t)}"*' for t in toks) or None


class Index:
    def __init__(self, db=None, *, read_only=False):
        db = db or config.DB
        if read_only:
            db = Path(db).absolute().as_uri() + "?mode=ro"
        self.con = sqlite3.connect(db, uri=read_only)
        self.con.row_factory = sqlite3.Row
        self.meta = store.read_meta(self.con)
        self.has_vectors = self.con.execute("SELECT 1 FROM vecs LIMIT 1").fetchone() is not None
        self.disabled_reason = ("embedding backend is none" if config.SETTINGS["backend"] == "none"
                                else None if self.has_vectors else "index has no vectors")
        self._qcache = {}
        self.status = {r["id"]: r["status"] for r in self.con.execute("SELECT id, status FROM cards")}
        self.date = {r["id"]: r["date"] for r in self.con.execute("SELECT id, date FROM cards")}
        tags = {r["id"]: json.loads(r["tags"] or "[]") for r in self.con.execute("SELECT id, tags FROM cards")}
        self.obs = {cid for cid, t in tags.items() if "observation" in t}
        self.tools = {cid for cid, t in tags.items() if "tool" in t}

    def _check_signature(self):
        stored = self.meta.get("signature")
        if stored and stored != self._endpoint(embed.signature):
            raise VectorSearchError("embedding signature differs from the index; run c2l build")

    @cached_property
    def dimension(self):
        rows, populated, smallest, largest = self.con.execute(
            "SELECT count(*), count(vec), min(length(vec)), max(length(vec)) FROM vecs").fetchone()
        if not rows:
            return 0
        dimension = self.meta.get("vector_dimension")
        if (rows != populated or smallest != largest or not largest or largest % 2
                or (dimension is not None and dimension != str(largest // 2))):
            raise VectorSearchError("stored embedding dimensions are inconsistent; run c2l build --reembed")
        return largest // 2

    def _check_dimension(self, dimension):
        if dimension != self.dimension:
            raise VectorSearchError(f"embedding dimension mismatch: endpoint {dimension}, index {self.dimension}; "
                                    "run c2l build --reembed")

    @staticmethod
    def _endpoint(call):
        try:
            return call()
        except (RuntimeError, OSError, ValueError) as e:
            raise VectorSearchError(f"embedding endpoint unavailable: {e}") from e

    def vector_status(self, endpoint=None) -> str:
        if self.disabled_reason:
            return f"off: {self.disabled_reason}"
        try:
            self._check_signature()
            if not self.dimension:
                return "off: index has no vectors"
            dimension, _, error = embed.check_endpoint() if endpoint is None else endpoint
            if error is not None:
                raise VectorSearchError(f"embedding endpoint unavailable: {error}")
            self._check_dimension(dimension)
        except VectorSearchError as e:
            return f"off: {e}"
        return "on"

    @cached_property
    def _vectors(self):
        rows = self.con.execute("SELECT card, kind, idx, vec FROM vecs").fetchall()
        owner = [(r["card"], r["kind"], r["idx"]) for r in rows]
        mat = np.vstack([np.frombuffer(r["vec"], dtype=np.float16) for r in rows]).astype(np.float32)
        return owner, mat

    def dense(self, q: str, n: int, exclude=None) -> list[str]:
        if self.disabled_reason:
            return []
        self._check_signature()
        if q not in self._qcache:
            expected_dimension = self.dimension
            vector = self._endpoint(lambda: embed.embed_queries([q])[0])
            if vector.shape != (expected_dimension,):
                self._check_dimension(vector.size)
                raise VectorSearchError("embedding response is not a one-dimensional vector")
            self._qcache[q] = vector
        owner, mat = self._vectors
        s = mat @ self._qcache[q]
        best: dict[str, float] = {}
        for sc, o in zip(s, owner):
            if exclude and o == exclude:
                continue
            if sc > best.get(o[0], -9):
                best[o[0]] = sc
        return sorted(best, key=best.get, reverse=True)[:n]

    def bm25(self, q: str, n: int, noq: bool = False) -> list[str]:
        m = fts_query(q)
        if not m:
            return []
        if noq:  # Exclude stored questions when evaluating held-out queries.
            m = "{title text keywords tags} : (" + m + ")"
        return [r[0] for r in self.con.execute(
            "SELECT id FROM fts WHERE fts MATCH ? ORDER BY bm25(fts, 0, 3, 1, 3, 1, 1) LIMIT ?", (m, n))]

    def search(self, q: str, k=5, mode="hybrid", exclude=None, pool=30, noq=False, *, allow_fallback=True) -> list[str]:
        if self.disabled_reason:
            if mode != "bm25" and not allow_fallback:
                raise VectorSearchError(self.disabled_reason)
            mode = "bm25"
        try:
            d = self.dense(q, pool, exclude) if mode in ("hybrid", "dense") else []
        except VectorSearchError as e:
            if mode != "hybrid" or not allow_fallback:
                raise
            _warn_fallback(e)
            d = []
        b = self.bm25(q, pool, noq) if mode in ("hybrid", "bm25") else []
        score: dict[str, float] = {}
        for lst in (d, b):
            for r, cid in enumerate(lst):
                score[cid] = score.get(cid, 0) + 1 / (RRF_K + r)
        for cid in score:
            if self.status.get(cid) == "superseded":
                score[cid] *= 0.6
            if cid in self.obs:
                score[cid] *= OBSERVATION_BOOST
            score[cid] *= 1 + RECENCY * self._fresh(self.date.get(cid))
        ranked = sorted(score, key=score.get, reverse=True)
        if not self.tools:
            return ranked[:k]
        out, room = [], max(1, int(k * TOOL_SHARE))
        for cid in ranked:
            if cid in self.tools:
                if not room:
                    continue
                room -= 1
            out.append(cid)
        return out[:k]

    @staticmethod
    def _fresh(date) -> float:
        """1.0 for today, halves every RECENCY_DAYS; 0 if the date is unknown. Newer snapshot wins a near tie."""
        try:
            age = max(0.0, (time.time() - time.mktime(time.strptime(date, "%Y-%m-%d"))) / 86400)
        except (TypeError, ValueError):
            return 0.0
        return 0.5 ** (age / RECENCY_DAYS)

    def card(self, cid: str) -> dict | None:
        r = self.con.execute("SELECT * FROM cards WHERE id=?", (cid,)).fetchone()
        if not r:
            return None
        d = dict(r)
        for f in ("tags", "keywords", "questions"):
            d[f] = json.loads(d[f])
        return d
