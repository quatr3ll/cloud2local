"""Check a Markdown vault for missing dates, stale notes, broken links and pending observations."""
import datetime as dt, re
from pathlib import Path
from . import notes_vocab, observe

_LINK = re.compile(r"\[\[([^\]|#]+)")
_WORD = re.compile(r"[\w][\w\-]{3,}", re.U)


def _is_template(p: Path) -> bool:
    return not p.stem.strip(".") or any(label in p.stem.casefold() for label in notes_vocab.aliases("template"))


def registry_names(text: str) -> list[tuple[str, list[str]]]:
    """Read registry rows and make search keys from the name and stack directory."""
    headers = {header for labels in notes_vocab.aliases("registry_headers") for header in labels}
    out = []
    for line in text.splitlines():
        if not line.startswith("|") or re.match(r"^\|\s*[-:]+", line):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 3 or cells[0].casefold() in headers:
            continue
        name = re.sub(r"[`*]", "", cells[0])
        keys = {name.lower(), re.sub(r"\(.*?\)", "", name).strip().lower()}
        keys.update(m.lower() for m in re.findall(r"stacks/([\w\-]+)", line))
        w = _WORD.findall(name)
        if w:
            keys.add(w[0].lower())
        out.append((name, sorted(k for k in keys if len(k) >= 3)))
    return out


def audit(vault: Path, stale_days: int = 7, registry: str = "", today: dt.date | None = None) -> dict:
    today = today or dt.date.today()
    paths = [p for p in sorted(vault.rglob("*.md")) if ".obsidian" not in p.relative_to(vault).parts]
    notes = {p.stem: p for p in paths
             if not notes_vocab.in_observation_folder(p.relative_to(vault)) and not _is_template(p)}
    every = {p.stem for p in paths}  # Templates and observations are valid link targets.
    texts = {n: p.read_text(encoding="utf-8", errors="replace") for n, p in notes.items()}
    r = {"notes": len(notes), "no_date": [], "stale": [], "no_command": [], "short": [], "broken_links": {}, "unregistered": [], "observations": observe.pending(vault, today)}
    for n, t in texts.items():
        fields, body = notes_vocab.front_matter(t)
        d = notes_vocab.note_date(fields)
        if d is None:
            r["no_date"].append(n)
        elif (today - d).days > stale_days and fields.get("reliability") != "stable":
            r["stale"].append((n, (today - d).days))
        if "`" not in body:
            r["no_command"].append(n)
        if len(body.strip()) < 300:
            r["short"].append(n)
        for l in _LINK.findall(t):
            if l.strip() not in every:
                r["broken_links"].setdefault(l.strip(), []).append(n)
    r["stale"].sort(key=lambda x: -x[1])
    if registry:
        hay = "\n".join(texts).lower() + "\n" + "\n".join(texts.values()).lower()
        for name, keys in registry_names(registry):
            if not any(k in hay for k in keys):
                r["unregistered"].append(name)
    return r


def render(r: dict, stale_days: int) -> str:
    v = notes_vocab.output_vocab()
    lines = [v["report"].format(count=r["notes"]), ""]

    def sec(title, items, fmt=str, cap=40):
        lines.append(f"## {title}: {len(items)}")
        lines.extend(f"- {fmt(i)}" for i in list(items)[:cap])
        if len(items) > cap:
            lines.append(v["more"].format(count=len(items) - cap))
        lines.append("")

    def age(item):
        return v["age"].format(name=item[0], days=item[1])

    sec(v["observations"], r["observations"], age)
    sec(v["stale"].format(days=stale_days), r["stale"], age)
    for key in ("no_date", "no_command", "short"):
        sec(v[key], r[key])
    sec(v["broken_links"], list(r["broken_links"].items()), lambda x: f"[[{x[0]}]] ← {', '.join(x[1][:3])}")
    if "unregistered" in r:
        sec(v["unregistered"], r["unregistered"])
    return "\n".join(lines)


def total_issues(r: dict) -> int:
    return sum(len(r[k]) for k in ("no_date", "stale", "no_command", "short", "broken_links", "unregistered", "observations"))
