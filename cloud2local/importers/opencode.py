"""OpenCode SQLite sessions, including the legacy message/part schema."""
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from itertools import groupby
from pathlib import Path

from . import Document


_CURRENT_ROWS = """
    SELECT s.id, s.title, s.time_created, m.id, m.type, m.data
    FROM session_v2 AS s
    JOIN session_message AS m ON m.session_id = s.id
    WHERE m.type IN ('user', 'assistant')
      AND (s.time_updated >= :since OR EXISTS (
          SELECT 1 FROM session_message AS recent
          WHERE recent.session_id = s.id AND recent.time_updated >= :since
      ))
    ORDER BY s.id, m.seq, m.id
"""

_LEGACY_ROWS = """
    SELECT s.id, s.title, s.time_created, m.id,
           json_extract(m.data, '$.role'), p.data
    FROM session AS s
    JOIN message AS m ON m.session_id = s.id
    JOIN part AS p ON p.session_id = s.id AND p.message_id = m.id
    WHERE json_extract(m.data, '$.role') IN ('user', 'assistant')
      AND json_extract(p.data, '$.type') = 'text'
      AND (s.time_updated >= :since OR EXISTS (
          SELECT 1 FROM message AS recent
          WHERE recent.session_id = s.id AND recent.time_updated >= :since
      ))
    ORDER BY s.id, m.time_created, m.id, p.time_created, p.id
"""


def _text_parts(data: str, role: str, current: bool):
    payload = json.loads(data)
    if current and role == "user":
        yield payload.get("text")
        return
    for part in (payload.get("content") or [] if current else [payload]):
        if isinstance(part, dict) and part.get("type") == "text":
            if not (part.get("synthetic") or part.get("ignored")):
                yield part.get("text")


def iter_documents(path: Path, since: float = 0.0):
    if not path.is_file():
        return
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        tables = {name for name, in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        current = {"session_v2", "session_message"} <= tables
        if not current and not {"session", "message", "part"} <= tables:
            raise sqlite3.OperationalError("Unsupported OpenCode session schema")
        rows = db.execute(_CURRENT_ROWS if current else _LEGACY_ROWS, {"since": since * 1000})
        for (session_id, title, created), session in groupby(rows, key=lambda row: row[:3]):
            turns = []
            for (_, role), message in groupby(session, key=lambda row: row[3:5]):
                body = "\n".join(
                    part.strip()
                    for row in message
                    for part in _text_parts(row[5], role, current)
                    if isinstance(part, str) and part.strip()
                )
                if body:
                    turns.append(f"**{role.title()}:** {body}")
            if turns:
                date = datetime.fromtimestamp(created / 1000, tz=timezone.utc).date().isoformat()
                yield Document(source=f"opencode:{session_id}", title=title or f"OpenCode {session_id}",
                               text="\n\n".join(turns), date=date, tags=["opencode"], kind="chat")
