"""Record observations alongside notes for later review and merge."""
import datetime as dt, json, re
from itertools import count
from pathlib import Path

from . import notes_vocab
from .redact import redact


def _slug(s: str) -> str:
    return re.sub(r"[^\w]+", "-", s.lower(), flags=re.U).strip("-")[:40] or "x"


def write(vault: Path, note: str, cmd: str, result: str, summary: str = "", today: dt.date | None = None) -> Path:
    """Write a dated observation without secrets, adding a suffix if the filename is taken."""
    note, cmd, result, summary = (redact(s)[0] for s in (note, cmd, result, summary))
    today = today or dt.date.today()
    v = notes_vocab.output_vocab()
    folder = vault / v["folder"]
    folder.mkdir(parents=True, exist_ok=True)
    fields = (
        (v["updated"], str(today)), (v["type"], v["observation"]),
        (v["status"], v["pending"]), (v["contradicts"], json.dumps(f"[[{note}]]", ensure_ascii=False)),
    )
    header = "\n".join(f"{key}: {value}" for key, value in fields)
    body = (f"---\n{header}\n---\n# {v['heading']}: {note}, {today}\n\n"
            + (f"{summary.strip()}\n\n" if summary.strip() else "")
            + f"{v['command']}: `{cmd.strip()}`\n\n{v['result']}:\n\n```\n{result.strip()}\n```\n")
    base = f"{today}-{_slug(note)}"
    for i in count(1):
        p = folder / (f"{base}.md" if i == 1 else f"{base}-{i}.md")
        try:
            with p.open("x", encoding="utf-8") as f:
                f.write(body)
            return p
        except FileExistsError:
            continue


def pending(vault: Path, today: dt.date | None = None) -> list[tuple[str, int]]:
    """Return observation stems and ages in days, oldest first."""
    today = today or dt.date.today()
    out = []
    for p in sorted(vault.rglob("*.md")):
        relative = p.relative_to(vault)
        if not notes_vocab.in_observation_folder(relative) or ".obsidian" in relative.parts:
            continue
        fields, _ = notes_vocab.front_matter(p.read_text(encoding="utf-8", errors="replace"))
        if fields.get("status") == "merged":
            continue
        date = notes_vocab.note_date(fields)
        out.append((p.stem, (today - date).days if date else 0))
    return sorted(out, key=lambda x: -x[1])
