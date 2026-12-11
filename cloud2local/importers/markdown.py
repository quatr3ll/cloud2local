"""Plain markdown notes/docs (agent memory folders, Obsidian, project docs)."""
import os, time
from pathlib import Path
from . import Document
from .. import notes_vocab


def _source(f: Path) -> str:
    """Full path: folders repeat (work/docs/README.md, home/docs/README.md), and each file needs its own cards."""
    path, home = os.path.realpath(f), os.path.realpath(Path.home())
    return "md:" + ("~" + path[len(home):] if path.startswith(home + os.sep) else path)


def iter_documents(path: Path, since: float = 0.0):
    files = [path] if path.is_file() else sorted(f for f in path.rglob("*.md") if not any(part.startswith(".") for part in f.relative_to(path).parts))
    for f in files:
        st = f.stat()
        if st.st_mtime < since:
            continue
        text = f.read_text(encoding="utf-8", errors="replace")
        fields, _ = notes_vocab.front_matter(text)
        observation = fields.get("type") == "observation" or notes_vocab.in_observation_folder(f)
        if observation and fields.get("status") == "merged":
            text = ""  # an empty document removes the cards imported while the observation was pending
        tags = ["markdown", "observation"] if observation else ["markdown"]
        date = notes_vocab.note_date(fields) or time.strftime("%Y-%m-%d", time.localtime(st.st_mtime))
        yield Document(source=_source(f), title=f.stem, text=text, date=str(date), tags=tags)
