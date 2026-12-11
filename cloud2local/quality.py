"""Cheap, deterministic noise filter for chunks. No model involved; every drop has a reason (counted in the import report)."""
import re
from .chunk import Chunk, est_tokens

_URL = re.compile(r"https?://\S+")
_LETTERS = re.compile(r"[^\W\d_]")
MIN_LETTERS = 40        # fewer letters than this = nothing to remember
MIN_TOKENS = 40         # shorter chunks are merged into the previous one of the same title
URL_RATIO = 0.35        # a chunk made of links ("Sources:" lists) carries no knowledge
NONALPHA_LINES = 0.6    # logs, tables, hex dumps


def reason(text: str) -> str | None:
    """Return why the chunk is noise, or None if it should be kept."""
    n = max(len(text), 1)
    if len(_LETTERS.findall(text)) < MIN_LETTERS:
        return "too-little-text"
    if sum(len(u) for u in _URL.findall(text)) / n > URL_RATIO:
        return "link-list"
    lines = [l for l in text.splitlines() if l.strip()]
    if lines and sum(1 for l in lines if len(_LETTERS.findall(l)) < 0.4 * len(l)) / len(lines) > NONALPHA_LINES:
        return "log-or-table"
    return None


def clean(chunks: list[Chunk], budget: int, stats: dict | None = None) -> list[Chunk]:
    """Merge tiny chunks into their predecessor (same title, fits the budget), then drop noise."""
    stats = stats if stats is not None else {}
    merged: list[Chunk] = []
    for c in chunks:
        if merged and est_tokens(c.text) < MIN_TOKENS and merged[-1].title == c.title \
                and est_tokens(merged[-1].text + "\n\n" + c.text) <= budget:
            merged[-1] = Chunk(c.title, merged[-1].text + "\n\n" + c.text)
            stats["merged"] = stats.get("merged", 0) + 1
        else:
            merged.append(c)
    out = []
    for c in merged:
        r = reason(c.text)
        if r:
            stats[r] = stats.get(r, 0) + 1
        else:
            out.append(c)
    return out
