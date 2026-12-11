"""Compare c2l retrieval modes across chunk sizes and corpus cleaning settings."""
import argparse, json, os, subprocess, sys, time
from contextlib import closing
from dataclasses import asdict, dataclass
from html import escape
from pathlib import Path

import numpy as np

STATES = ("raw", "cleaned", "tools", "naive")
MODES = ("bm25", "dense", "hybrid")
SPLITS = ("dev", "test")
ROOT = Path(__file__).resolve().parents[1]
DECISION_RULE = (
    "Decision rule (fixed before running): hybrid stays the default only if its test R@5 exceeds BM25 by >= 5 percentage points "
    "(cleaned corpus, each at its dev-chosen chunk size); otherwise the default becomes BM25-only (no embedding model)."
)


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    expected: str
    split: str
    kind: str = "legacy"
    doc_id: str = ""
    overlap: float | None = None


@dataclass(frozen=True)
class Rank:
    lenient: int | None
    strict: int | None


def load_questions(path: Path, legacy_split: str = "dev") -> list[Question]:
    questions = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split("\t")
        try:
            if len(fields) not in (3, 7):
                raise ValueError("expected 3 or 7 TSV columns")
            qid, question, expected = fields[:3]
            if expected.startswith("LIVE:"):
                continue
            if not all((qid.strip(), question.strip(), expected.strip())):
                raise ValueError("id, question and expected must be nonempty")
            if len(fields) == 3:
                questions.append(Question(qid, question, expected, legacy_split))
                continue
            split, kind, doc_id, score = fields[3:]
            if split not in SPLITS or kind not in ("natural", "paraphrase"):
                raise ValueError("invalid split or kind")
            score = float(score)
            if not 0 <= score <= 1:
                raise ValueError("overlap must be between 0 and 1")
            questions.append(Question(qid, question, expected, split, kind, doc_id, score))
        except ValueError as e:
            raise ValueError(f"{path}:{n}: {e}") from e
    return questions


def rank_cards(question: Question, cards) -> Rank:
    lenient = strict = None
    expected = question.expected.casefold()
    for rank, card in enumerate(cards, 1):
        if expected in card["text"].casefold():
            lenient = lenient or rank
            if question.doc_id and card["source"] == question.doc_id:
                strict = rank
            if strict or not question.doc_id:
                break
    return Rank(lenient, strict)


def classify_origins(questions, cards) -> list[str]:
    pending = {}
    origins = ["tools-only"] * len(questions)
    for i, q in enumerate(questions):
        pending.setdefault(q.doc_id, {})[i] = q.expected.casefold()
    for card in cards:
        for source in ("", card["source"]):
            if not (expected := pending.get(source)):
                continue
            text = card["text"].casefold()
            for i, answer in list(expected.items()):
                if answer in text:
                    origins[i] = "dialogue"
                    del expected[i]
            if not expected:
                del pending[source]
        if not pending:
            break
    return origins


def hit(rank: int | None, k: int) -> bool:
    return rank is not None and rank <= k


def metrics(results, k: int = 5) -> dict:
    results = list(results)
    n = len(results)
    strict = [r.strict for q, r in results if q.doc_id]
    return {"n": n,
            "r1": sum(r.lenient == 1 for _, r in results) / n if n else None,
            "rk": sum(hit(r.lenient, k) for _, r in results) / n if n else None,
            "mrr": sum(1 / r.lenient for _, r in results if hit(r.lenient, k)) / n if n else None,
            "strict_rk": sum(hit(r, k) for r in strict) / len(strict) if strict else None,
            "strict_n": len(strict)}


def paired_bootstrap(candidate, baseline, *, resamples: int = 10000, seed: int = 0) -> dict:
    losses = wins = ties = 0
    for new, old in zip(candidate, baseline, strict=True):
        wins += new > old
        losses += new < old
        ties += new == old
    n = wins + losses + ties
    if not n:
        return {"delta_pp": None, "ci95_pp": None, "wins": wins, "losses": losses, "ties": ties}
    # Each resampled question contributes one of -1, 0, +1. Sampling the counts is equivalent.
    draws = np.random.default_rng(seed).multinomial(n, np.array([losses, ties, wins]) / n, size=resamples)
    estimates = (draws[:, 2] - draws[:, 0]) * (100 / n)
    return {"delta_pp": (wins - losses) * (100 / n),
            "ci95_pp": np.percentile(estimates, [2.5, 97.5]).tolist(),
            "wins": wins, "losses": losses, "ties": ties}


HARNESSES = ("claude", "codex", "gemini", "opencode")


def source_spec(text: str) -> tuple[str, str]:
    """`notes/` -> markdown; `claude:~/.claude/projects` -> that harness's importer (path optional: `codex:`)."""
    kind, sep, path = text.partition(":")
    if sep and kind in HARNESSES:
        return kind, str(Path(path).expanduser()) if path else ""
    return "markdown", text


def _source_specs(sources, state):
    specs = [source_spec(str(source)) for source in sources]
    for kind, _ in specs:
        if state == "naive" and kind in ("gemini", "opencode"):
            raise ValueError(f"naive state does not support {kind} sources")
    return specs


def prepare_index(home: Path, state: str, chunk: int, sources: list[str], rebuild: bool, since_days: float = 0):
    specs = _source_specs(sources, state)
    db = home / "index.sqlite"
    if db.is_file() and not rebuild:
        return db, None
    for path in (home / "cards").glob("*.jsonl"):
        path.unlink()
    env = os.environ | {"C2L_HOME": str(home), "PYTHONPATH": os.pathsep.join(
        filter(None, (str(ROOT), os.environ.get("PYTHONPATH"))))}
    cli = [sys.executable, "-m", "cloud2local.cli"]
    for kind, path in specs:
        naive_harness = state == "naive" and kind != "markdown"
        command = [sys.executable, str(ROOT / "eval" / "naive_import.py")] if naive_harness else cli + ["import"]
        flags = ["--no-filter"] if state in ("raw", "naive") and not naive_harness else []
        flags += ["--tools"] if state == "tools" and kind in ("claude", "codex") else []
        extra = ["--since-days", str(since_days)] if since_days and kind != "markdown" else []
        subprocess.run(command + [kind] + ([path] if path else []) + ["--chunk-tokens", str(chunk)] + flags + extra,
                       env=env, check=True)
    start = time.perf_counter()
    subprocess.run(cli + ["build"], env=env, check=True)
    return db, time.perf_counter() - start


def run_matrix(a, questions):
    sys.path.insert(0, str(ROOT))
    from cloud2local.search import Index

    corpora, ranks, ranks_at_five = {}, {}, {}
    dialogue_state = next((state for state in ("raw", "cleaned") if state in a.states), None)
    origins = ["tools-only"] * len(questions) if "naive" in a.states and dialogue_state else None
    extra_ranks = a.k < 5 and {"naive", "cleaned"}.issubset(a.states)
    for state in a.states:
        for chunk in a.chunks:
            home = a.work / f"{state}-{chunk}"
            db, seconds = prepare_index(home, state, chunk, a.sources, a.rebuild, a.since_days)
            index = Index(db, read_only=True)
            with closing(index.con):
                cards = index.con.execute("SELECT count(*) FROM cards").fetchone()[0]
                corpora[state, chunk] = {"cards": cards, "build_seconds": seconds, "reused": seconds is None,
                                         "index_meta": index.meta}
                if origins is not None and state == dialogue_state:
                    pending = [i for i, origin in enumerate(origins) if origin == "tools-only"]
                    if pending:
                        chunk_origins = classify_origins([questions[i] for i in pending],
                                                        index.con.execute("SELECT source, text FROM cards"))
                        for i, origin in zip(pending, chunk_origins):
                            origins[i] = origin
                for mode in a.modes:
                    key = (state, chunk, mode)
                    results = ranks[key] = []
                    at_five = ranks_at_five.setdefault(key, []) if extra_ranks and state in ("naive", "cleaned") else None
                    for q in questions:
                        limit = 5 if at_five is not None and q.split == "test" else a.k
                        ids = index.search(q.question, limit, mode=mode, pool=max(limit, 30), allow_fallback=False)
                        rank = rank_cards(q, (index.card(cid) for cid in ids))
                        if at_five is not None:
                            at_five.append(rank)
                        results.append(Rank(rank.lenient if hit(rank.lenient, a.k) else None,
                                            rank.strict if hit(rank.strict, a.k) else None))
    return corpora, ranks, origins, ranks_at_five


def _table(headers, rows) -> list[str]:
    return ["| " + " | ".join(map(str, row)) + " |" for row in (headers, ["---"] * len(headers), *rows)]


def _pct(value):
    return "—" if value is None else f"{value:.1%}"


def _cell(value):
    return escape(str(value), quote=False).replace("|", "&#124;")


def _naive_comparison(corpora, ranks, selected, test, origins):
    lines = ["", "## Naive vs c2l", ""]
    subsets = {"overall": test}
    for origin in ("dialogue", "tools-only"):
        subsets[origin] = [i for i in test if origins[i] == origin]
    recall_rows, bootstrap_rows, cost_rows = [], [], []

    def chosen(state, mode):
        keys = [key for key in ranks if key[0] == state and key[2] == mode]
        return selected.get((state, mode), keys[0] if len(keys) == 1 else None)

    def seconds(corpus):
        value = corpus["build_seconds"]
        return "reused" if value is None else f"{value:.2f}"

    for mode in MODES:
        naive, cleaned = chosen("naive", mode), chosen("cleaned", mode)
        if naive is None or cleaned is None:
            continue
        for origin, indices in subsets.items():
            old = [hit(ranks[naive][i].lenient, 5) for i in indices]
            new = [hit(ranks[cleaned][i].lenient, 5) for i in indices]
            n = len(indices)
            recall_rows.append((mode, origin, n, _pct(sum(old) / n if n else None), _pct(sum(new) / n if n else None)))
            if origin == "dialogue":
                pair = paired_bootstrap(new, old)
                low, high = pair["ci95_pp"] or (None, None)
                bootstrap_rows.append((mode, n, "—" if low is None else f"{pair['delta_pp']:+.2f}",
                                       "—" if low is None else f"[{low:+.2f}, {high:+.2f}]"))
        nc, cc = corpora[naive[:2]], corpora[cleaned[:2]]
        ratio = f"{nc['cards'] / cc['cards']:.2f}×" if cc["cards"] else "—"
        cost_rows.append((mode, naive[1], nc["cards"], seconds(nc), cleaned[1], cc["cards"], seconds(cc), ratio))

    if not recall_rows:
        return lines + ["Unavailable. This comparison requires naive and cleaned runs at selected chunks."]
    lines += _table(("Mode", "Origin", "n", "Naive R@5", "Cleaned R@5"), recall_rows)
    lines += ["", "### Paired bootstrap on dialogue questions", ""]
    lines += _table(("Mode", "n", "Cleaned − naive (pp)", "95% CI (pp)"), bootstrap_rows)
    lines += ["", "### Corpus size and build time", ""]
    lines += _table(("Mode", "Naive chunk", "Naive cards", "Naive build seconds", "Cleaned chunk",
                      "Cleaned cards", "Cleaned build seconds", "Naive / cleaned cards"), cost_rows)
    return lines


def report(questions, corpora, ranks, k, origins=None, ranks_at_five=None):
    selected, comparisons = {}, {}
    grouped = {split: [i for i, q in enumerate(questions) if q.split == split] for split in SPLITS}
    kinds = {split: sorted({questions[i].kind for i in indices}) for split, indices in grouped.items()}

    def score(key, split, kind=None):
        return metrics(((questions[i], ranks[key][i]) for i in grouped[split]
                        if kind is None or questions[i].kind == kind), k)

    if grouped["dev"]:
        dev_scores = {key: score(key, "dev") for key in ranks}

        def order(key):
            m = dev_scores[key]
            return m["rk"], m["mrr"], -key[1]

        for key in ranks:
            state, _, mode = key
            previous = selected.get((state, mode))
            if previous is None or order(key) > order(previous):
                selected[state, mode] = key

    bm25 = selected.get(("cleaned", "bm25"))
    hybrid = selected.get(("cleaned", "hybrid"))
    test = grouped["test"]
    if bm25 and test:
        baseline = [hit(ranks[bm25][i].lenient, k) for i in test]
        for mode in ("hybrid", "dense"):
            key = selected.get(("cleaned", mode))
            if key:
                comparisons[mode] = paired_bootstrap([hit(ranks[key][i].lenient, k) for i in test], baseline)

    delta = comparisons.get("hybrid", {}).get("delta_pp")
    verdict = "Insufficient data. The rule requires dev and test questions and cleaned BM25 and hybrid runs."
    if delta is not None:
        # Compare integer hit counts against 5 percent to handle the threshold exactly.
        pair = comparisons["hybrid"]
        stays = 20 * (pair["wins"] - pair["losses"]) >= len(test)
        verdict = ("Hybrid stays the default" if stays else "The default becomes BM25-only") + f" ({delta:+.2f} pp)."

    recall = f"R@{k}"
    lines = ["# Retrieval evaluation", "", DECISION_RULE, "", f"**Verdict.** {verdict}"]
    if k != 5:
        lines += ["", f"This run uses {recall} for selection, comparison, and the verdict. The rule above specifies R@5."]
    lines += ["", "## Corpora", ""]
    lines += _table(("State", "Chunk", "Cards", "Build seconds"), [
        (state, chunk, c["cards"], "reused" if c["reused"] else f"{c['build_seconds']:.2f}")
        for (state, chunk), c in corpora.items()
    ])

    headers = ("State", "Chunk", "Mode", "Kind", "n", "R@1", recall, "MRR", f"Strict {recall}", "Strict n")
    for split, keys, heading in (("dev", ranks, "Dev matrix"), ("test", selected.values(), "Test at dev-chosen chunks")):
        rows = []
        for key in keys:
            for kind in (None, *kinds[split]):
                m = score(key, split, kind)
                rows.append((*key, kind or "pooled", m["n"], _pct(m["r1"]), _pct(m["rk"]),
                             "—" if m["mrr"] is None else f"{m['mrr']:.3f}", _pct(m["strict_rk"]), m["strict_n"]))
        lines += ["", "## " + heading, ""]
        lines += _table(headers, rows) if rows else ["No configurations selected."]
        if split == "dev" and selected:
            lines += ["", "### Chosen on dev", ""]
            lines += _table(("State", "Chunk", "Mode", recall, "MRR"), [
                (*key, _pct(dev_scores[key]["rk"]), f"{dev_scores[key]['mrr']:.3f}") for key in selected.values()
            ])

    lines += ["", "## Paired test comparisons on cleaned corpora", ""]
    rows = []
    for mode, pair in comparisons.items():
        low, high = pair["ci95_pp"]
        rows.append((f"{mode} vs bm25", f"{pair['delta_pp']:+.2f}", f"[{low:+.2f}, {high:+.2f}]",
                     pair["wins"], pair["losses"], pair["ties"]))
    lines += _table(("Comparison", f"Δ {recall} (pp)", "95% CI (pp)", "Won", "Lost", "Tied"), rows) if rows else ["Unavailable."]

    lines += ["", "## Test ablations", "", "### Raw vs cleaned at each mode’s cleaned dev-chosen chunk", ""]
    rows = []
    for (state, mode), cleaned in selected.items():
        raw = ("raw", cleaned[1], mode)
        if state == "cleaned" and raw in ranks:
            rows.append((mode, cleaned[1], _pct(score(raw, "test")["rk"]), _pct(score(cleaned, "test")["rk"])))
    lines += _table(("Mode", "Chunk", f"Raw {recall}", f"Cleaned {recall}"), rows) if rows else ["Unavailable."]
    lines += ["", "### Chunk size on cleaned corpora", ""]
    rows = [(mode, chunk, _pct(score((state, chunk, mode), "test")["rk"]))
            for state, chunk, mode in ranks if state == "cleaned" and mode in ("bm25", "hybrid")]
    lines += _table(("Mode", "Chunk", recall), rows) if rows else ["Unavailable."]

    lines += ["", "## Test questions with different BM25 and hybrid ranks", ""]
    rows = []
    if bm25 and hybrid and test:
        for i in test:
            b, h = ranks[bm25][i].lenient, ranks[hybrid][i].lenient
            if b != h:
                q = questions[i]
                rows.append((_cell(q.id), q.kind, _cell(q.question), _cell(q.expected), b or "—", h or "—"))
        lines += _table(("ID", "Kind", "Question", "Expected", "BM25 rank", "Hybrid rank"), rows) if rows else ["None."]
    else:
        lines += ["Unavailable."]
    if origins is not None:
        lines += _naive_comparison(corpora, ranks | (ranks_at_five or {}), selected, test, origins)
    return "\n".join(lines) + "\n"


def _csv_list(value, parse, choices=None):
    try:
        values = [parse(item.strip()) for item in value.split(",")]
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from e
    if choices and any(item not in choices for item in values):
        raise argparse.ArgumentTypeError(f"expected a comma-separated list from {', '.join(choices)}")
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("list values must be unique")
    return values


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sources", nargs="+", required=True, type=str,
                    help="notes dirs (markdown) or harness:path, e.g. claude:~/.claude/projects, codex:")
    ap.add_argument("--since-days", type=float, default=0, help="harness sources: only sessions updated in the last N days")
    ap.add_argument("--questions", action="append", required=True, type=Path)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--chunks", type=lambda s: _csv_list(s, int), default="150,350,700")
    ap.add_argument("--states", type=lambda s: _csv_list(s, str, STATES), default="raw,cleaned")
    ap.add_argument("--modes", type=lambda s: _csv_list(s, str, MODES), default="bm25,dense,hybrid")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--legacy-split", choices=SPLITS, default="dev")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    if a.k < 1 or min(a.chunks) < 1:
        ap.error("--k and chunk sizes must be positive")
    json_path = a.out.with_suffix(".json")
    if json_path == a.out:
        ap.error("--out must be a Markdown path distinct from the JSON report")
    try:
        specs = _source_specs(a.sources, "naive" if "naive" in a.states else "raw")
        for source, (kind, path) in zip(a.sources, specs):
            if (kind == "markdown" or path) and not Path(path).exists():
                ap.error(f"source not found: {source}")
        questions = [q for path in a.questions for q in load_questions(path, a.legacy_split)]
        if not questions:
            ap.error("no retrieval questions")
        corpora, ranks, origins, ranks_at_five = run_matrix(a, questions)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(report(questions, corpora, ranks, a.k, origins, ranks_at_five), encoding="utf-8")
        raw = {"k": a.k, "questions": [dict(asdict(q), origin=origins[i]) if origins is not None else asdict(q)
                                       for i, q in enumerate(questions)],
               "corpora": [dict(state=state, chunk=chunk, **c) for (state, chunk), c in corpora.items()],
               "runs": [{"state": state, "chunk": chunk, "mode": mode, "ranks": [asdict(r) for r in results]}
                        for (state, chunk, mode), results in ranks.items()]}
        json_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as e:
        ap.exit(1, f"retrieval_eval: {e}\n")
    print(f"{a.out} and {json_path}")


if __name__ == "__main__":
    main()
