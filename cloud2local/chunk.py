"""Structure-aware chunker: split markdown by headings, pack paragraphs into a token budget.

Deterministic and free. An LLM rewrite is only worth it for noisy text (chat sessions), see importers.
"""
import re
from dataclasses import dataclass

_HEAD = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_SENT = re.compile(r"(?<=[.!?…])\s+")


def est_tokens(text: str) -> int:
    """Cheap estimate: ~3.2 chars/token for mixed Russian/English text. Swap for a real tokenizer if needed."""
    return max(1, round(len(text) / 3.2))


@dataclass
class Chunk:
    title: str  # heading path, e.g. "Server > Backups"
    text: str


def _split_long(par: str, budget: int) -> list[str]:
    if est_tokens(par) <= budget:
        return [par]
    out, cur = [], ""
    for s in _SENT.split(par):
        while est_tokens(s) > budget:  # one giant sentence/line: hard cut
            n = int(budget * 3.2)
            cut = max(s.rfind(" ", 0, n), s.rfind("\n", 0, n))
            cut = cut if cut > n // 2 else n
            if cur:
                out.append(cur); cur = ""
            out.append(s[:cut].strip()); s = s[cut:].strip()
        if cur and est_tokens(cur + " " + s) > budget:
            out.append(cur); cur = s
        else:
            cur = (cur + " " + s).strip()
    if cur:
        out.append(cur)
    return out


def chunk_markdown(text: str, budget: int = 350, base_title: str = "", headings: bool = True) -> list[Chunk]:
    if budget < 1:
        raise ValueError("chunk budget must be positive")
    sections: list[tuple[list[str], list[str]]] = [([], [])]  # (heading path, lines)
    path: list[tuple[int, str]] = []
    fence = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            fence = not fence
        m = None if fence or not headings else _HEAD.match(line)
        if m:
            lvl = len(m.group(1))
            path = [p for p in path if p[0] < lvl] + [(lvl, m.group(2))]
            sections.append(([p[1] for p in path], []))
        else:
            sections[-1][1].append(line)
    chunks: list[Chunk] = []
    for heads, lines in sections:
        body = "\n".join(lines).strip()
        if not body:
            continue
        title = " > ".join(([base_title] if base_title else []) + heads) or base_title
        pars: list[str] = []
        for p in re.split(r"\n\s*\n", body):
            pars += _split_long(p.strip(), budget)
        cur = ""
        for p in pars:
            if cur and est_tokens(cur + "\n\n" + p) > budget:
                chunks.append(Chunk(title, cur)); cur = p
            else:
                cur = (cur + "\n\n" + p) if cur else p
        if cur:
            chunks.append(Chunk(title, cur))
    return chunks
