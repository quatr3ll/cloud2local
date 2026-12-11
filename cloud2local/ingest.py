"""Shared pipeline: Document -> redact -> chunk -> cards jsonl (one file per source document, so re-imports are idempotent)."""
import hashlib, json, os, re
from dataclasses import replace
from pathlib import Path
from . import config
from .chunk import chunk_markdown
from .importers import Document
from .quality import clean
from .redact import redact


def card_file(source: str) -> Path:
    """File with the cards of one source. A hash tells apart sources that look the same as file names (md:a/b_c.md, md:a_b/c.md)."""
    plain = source.replace(":", "_")
    name = re.sub(r"[^\w.-]+", "_", plain)
    if name != plain or len(name) > 80:
        name = f"{name[:80]}-{hashlib.sha1(source.encode()).hexdigest()[:10]}"
    return config.CARDS_DIR / (name + ".jsonl")


def save_cards(source: str, cards: list[dict]) -> int:
    """Replace the cards of a source in one step, so an interrupted import or a parallel build never sees half of them."""
    out = card_file(source)
    if not cards:
        out.unlink(missing_ok=True)
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cards), encoding="utf-8")
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    return len(cards)


def forget(source: str) -> bool:
    """Remove everything imported from a source. Return whether there was anything."""
    files = [f for s in (source, "distill:" + source) if (f := card_file(s)).exists()]
    for f in files:
        f.unlink()
    return bool(files)


def redact_document(doc: Document) -> tuple[Document, int]:
    """Clean every field: titles come from the first message, sources and tags from file names."""
    hits = 0

    def clean_field(text: str) -> str:
        nonlocal hits
        text, n = redact(text)
        hits += n
        return text

    doc = replace(doc, source=clean_field(doc.source), title=clean_field(doc.title), text=clean_field(doc.text),
                  tags=[clean_field(t) for t in doc.tags], tools=[clean_field(t) for t in doc.tools])
    return doc, hits


def _fresh(chunks, seen: set, stats: dict) -> list:
    out = []
    for c in chunks:
        h = hashlib.sha1(" ".join(c.text.split()).encode()).hexdigest()
        if h in seen:
            stats["duplicate"] = stats.get("duplicate", 0) + 1
        else:
            seen.add(h); out.append(c)
    return out


def write_document(doc: Document, budget: int | None = None, stats: dict | None = None,
                   seen: set | None = None, *, no_filter: bool = False) -> tuple[int, int]:
    """Return (cards written, secrets redacted). `stats` collects drop reasons; `seen` dedupes identical chunks across documents
    (resumed/forked sessions repeat their history)."""
    stats = stats if stats is not None else {}
    seen = seen if seen is not None else set()
    budget = budget or config.CHUNK_TOKENS
    source = doc.source
    doc, hits = redact_document(doc)
    chunks = []  # (card id prefix, extra tags, chunk)
    for prefix, tags, text in (("", [], doc.text), ("t", ["tool"], "\n\n".join(doc.tools))):
        part = chunk_markdown(text, budget, doc.title, headings=doc.kind != "chat")
        if not no_filter:
            part = _fresh(clean(part, budget, stats), seen, stats)
        chunks += [(f"{prefix}{i}", tags, c) for i, c in enumerate(part)]
    return save_cards(source, [
        {"id": f"{doc.source}#{i}-{hashlib.sha1(c.text.encode()).hexdigest()[:6]}", "title": c.title or doc.title, "text": c.text,
         "source": doc.source, "date": doc.date, "status": "unknown", "tags": doc.tags + tags} for i, tags, c in chunks]), hits
