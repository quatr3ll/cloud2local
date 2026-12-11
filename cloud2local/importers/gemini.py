"""Gemini CLI chat snapshots and Antigravity CLI's readable transcripts."""
import json
from pathlib import Path
from time import localtime, strftime

from . import Document


def _agy_transcripts(path: Path):
    for session in sorted(path.iterdir()) if path.is_dir() else []:
        logs = session / ".system_generated" / "logs"
        transcript = logs / "transcript.jsonl"
        if not transcript.is_file():
            transcript = logs / "transcript_full.jsonl"
        if transcript.is_file():
            yield transcript


def _agy_turns(file: Path):
    with file.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not isinstance(row, dict):
                continue
            match row.get("source"), row.get("type"):
                case "USER_EXPLICIT", "USER_INPUT":
                    role = "User"
                case "MODEL", "PLANNER_RESPONSE":
                    role = "Assistant"
                case _:
                    continue
            yield role, row.get("content"), row.get("created_at")


def _gemini_turns(session: dict):
    for message in session.get("messages") or []:
        if not isinstance(message, dict):
            continue
        role = message.get("type")
        if role not in ("user", "gemini"):
            continue
        content = message.get("content")
        if isinstance(content, list):
            content = "\n".join(
                part["text"].strip()
                for part in content
                if isinstance(part, dict) and isinstance(part.get("text"), str)
                and part.get("type", "text") == "text" and not part.get("thought")
                and not (part.keys() & {"functionCall", "functionResponse"})
                and part["text"].strip()
            )
        yield "User" if role == "user" else "Assistant", content, message.get("timestamp")


def iter_documents(path: Path, since: float = 0.0):
    if path.is_file():
        files = [path]
    else:
        files = sorted({*path.glob("tmp/*/chats/*.json"), *path.glob("*/chats/*.json"),
                        *path.glob("chats/*.json")})
        if path.name == "chats":
            files.extend(sorted(path.glob("*.json")))
        for brain in (path / "antigravity-cli" / "brain", path / "brain", path):
            files.extend(_agy_transcripts(brain))

    for file in files:
        mtime = file.stat().st_mtime
        if mtime < since:
            continue
        date = ""
        if file.name in ("transcript.jsonl", "transcript_full.jsonl"):
            session_id = file.parents[2].name
            turns = _agy_turns(file)
            tags = ["gemini", "antigravity"]
        elif file.suffix == ".json":
            try:
                session = json.loads(file.read_text(encoding="utf-8", errors="replace"))
            except ValueError:
                continue
            if not isinstance(session, dict):
                continue
            session_id = session.get("sessionId") or file.stem
            date = (session.get("startTime") or "")[:10]
            turns = _gemini_turns(session)
            tags = ["gemini"]
        else:
            continue
        dialogue = []
        for role, body, timestamp in turns:
            if isinstance(body, str) and (body := body.strip()):
                date = date or (timestamp or "")[:10]
                dialogue.append(f"**{role}:** {body}")
        if dialogue:
            yield Document(source=f"gemini:{session_id}", title=f"Gemini {session_id}",
                           text="\n\n".join(dialogue), date=date or strftime("%Y-%m-%d", localtime(mtime)),
                           tags=tags, kind="chat")
