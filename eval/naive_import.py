"""Import text records from Claude Code and Codex session JSONL for retrieval evaluation."""
import argparse, json, sys, time
from itertools import groupby
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cloud2local import config, ingest
from cloud2local.cli import DEFAULT_PATHS
from cloud2local.importers import Document, claude, codex


_CLAUDE_DIALOGUE_PREFIXES = (
    "<system-reminder>", "<command-", "<local-command", "<task-notification>",
    "<bash-", "[Request interrupted", "Caveat:",
)
_IMAGE_TYPES = ("image", "image_url", "input_image", "output_image")
_ROLES = {"user_message": "User", "agent_message": "Assistant", "agent_reasoning": "Thinking"}
_METADATA = {
    "type", "role", "id", "uuid", "session_id", "sessionId", "parentUuid", "timestamp",
    "cwd", "gitBranch", "version", "entrypoint", "userType", "sessionKind", "slug",
    "model", "requestId", "call_id", "tool_use_id", "mime_type", "media_type",
    "signature", "encrypted_content", "internal_chat_message_metadata_passthrough",
}


def _images(value):
    """Keep image links and replace embedded image data before rendering."""
    if isinstance(value, str) and value.startswith("data:image/"):
        return "[image]"
    if isinstance(value, list):
        return [_images(part) for part in value]
    if isinstance(value, dict):
        if value.get("type") in _IMAGE_TYPES:
            url = value.get("image_url") or value.get("url") or value.get("source") or value.get("path")
            if isinstance(url, dict):
                url = url.get("url")
            return url if isinstance(url, str) and url and not url.startswith("data:") else "[image]"
        return {key: _images(part) for key, part in value.items()}
    return value


def _content(value):
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return "\n".join(filter(None, map(_content, value)))
    if isinstance(value, dict) and value.get("type") != "redacted_thinking":
        return "\n".join(filter(None, (_content(part) for key, part in value.items() if key not in _METADATA)))
    return ""


def _block(value, role):
    if isinstance(value, dict):
        kind = value.get("type")
        if kind in ("tool_use", "function_call", "custom_tool_call", "server_tool_use"):
            arguments = value.get("arguments", value.get("input", {}))
            if kind in ("tool_use", "server_tool_use") or not isinstance(arguments, str):
                arguments = json.dumps(arguments, ensure_ascii=False)
            return f"Tool call ({value.get('name') or 'unknown'})", arguments or "{}"
        if kind in ("tool_result", "function_call_output", "custom_tool_call_output") or (
                isinstance(kind, str) and kind.endswith("_tool_result")):
            return "Tool result", _content(value.get("output", value.get("content")))
        if kind in ("thinking", "reasoning"):
            return "Thinking", _content([value.get(key) for key in ("thinking", "summary", "content", "text")])
    return role, _content(value)


def _render_record(payload, kind, message=None):
    label = _ROLES.get(kind) or kind.replace("_", " ").replace("-", " ").capitalize()
    if isinstance(message, dict):
        body = message.get("content")
        role = (message.get("role") or label).title()
        blocks = _images(body) if isinstance(body, list) else [_images(body)]
        parts = ((name, text) for name, text in (_block(block, role) for block in blocks) if text)
        turns = []
        for name, group in groupby(parts, key=lambda part: part[0]):
            if name.startswith("Tool "):
                turns.extend(f"**{name}:** {text}" for _, text in group)
            else:
                turns.append(f"**{name}:** " + "\n".join(text for _, text in group))
        if turns:
            return "\n".join(turns)
    name, text = _block(_images(payload), label)
    return f"**{name}:** {text}" if text else ""


def _dialogue_date(kind, row, payload):
    """Use the first turn the dialogue importer would keep, even if tools came earlier."""
    if kind == "claude":
        if row.get("type") not in ("user", "assistant") or row.get("isSidechain"):
            return ""
        message = row.get("message")
        body = claude._text(message.get("content")) if isinstance(message, dict) else ""
        kept = body and not body.startswith(_CLAUDE_DIALOGUE_PREFIXES)
    else:
        role = payload.get("role")
        if row.get("type") != "response_item" or payload.get("type") != "message" or role not in ("user", "assistant"):
            return ""
        part_type = "input_text" if role == "user" else "output_text"
        kept = any(isinstance(part, dict) and part.get("type") == part_type
                   and isinstance(body := part.get("text"), str) and (body := body.strip())
                   and (role != "user" or not body.startswith(codex._CONTEXT_PREFIXES))
                   for part in payload.get("content") or [])
    return (row.get("timestamp") or "")[:10] if kept else ""


def iter_documents(kind, path, since=0.0):
    if kind not in ("claude", "codex"):
        raise ValueError(f"naive import does not support {kind}")
    path = Path(path).expanduser()
    pattern = "*.jsonl" if kind == "claude" else "rollout-*.jsonl"
    files = [path] if path.is_file() else sorted(path.rglob(pattern))
    for file in files:
        mtime = file.stat().st_mtime
        if mtime < since:
            continue
        session_id, date, title, turns = file.stem, "", "", []
        with file.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict):
                    continue
                payload = row.get("payload")
                if not isinstance(payload, dict):
                    payload = row
                if kind == "claude" and row.get("type") == "ai-title":
                    title = row.get("aiTitle") or row.get("title") or title
                if kind == "codex" and row.get("type") == "session_meta":
                    session_id = payload.get("id") or payload.get("session_id") or session_id
                    date = (payload.get("timestamp") or row.get("timestamp") or "")[:10] or date
                date = date or _dialogue_date(kind, row, payload)
                if kind == "claude":
                    turn = _render_record(row, row.get("type") or "record", row.get("message"))
                else:
                    message = payload if payload.get("role") else None
                    turn = _render_record(payload, payload.get("type") or row.get("type") or "record", message)
                if turn:
                    turns.append(turn)
        if turns:
            if kind == "claude":
                title = title or f"{file.parent.name}/{file.stem[:8]}"
                tags = ["claude", file.parent.name]
            else:
                title, tags = f"Codex {session_id}", ["codex"]
                date = date or time.strftime("%Y-%m-%d", time.localtime(mtime))
            yield Document(f"{kind}:{session_id}", title, "\n\n".join(turns), date, tags, kind="chat")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("kind", choices=("claude", "codex"))
    ap.add_argument("path", nargs="?", type=Path)
    ap.add_argument("--since-days", type=float, default=0)
    ap.add_argument("--chunk-tokens", type=int)
    a = ap.parse_args()
    since = time.time() - a.since_days * 86400 if a.since_days else 0.0
    docs = cards = secrets = 0
    for doc in iter_documents(a.kind, a.path or DEFAULT_PATHS[a.kind], since):
        n, s = ingest.write_document(doc, a.chunk_tokens, no_filter=True)
        docs += 1
        cards += n
        secrets += s
    print(f"{docs} documents -> {cards} cards in {config.CARDS_DIR} ({secrets} secrets redacted). Next: c2l build")


if __name__ == "__main__":
    main()
