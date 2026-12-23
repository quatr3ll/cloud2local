"""Claude Code sessions: ~/.claude/projects/<project>/<session>.jsonl. Keeps only the human-readable dialogue
(user text and assistant text); thinking and bookkeeping records are dropped, and so are tool calls unless tools=True (see tools.py)."""
import json
from pathlib import Path
from . import Document, tools as tool_log


def _text(content) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "\n".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text").strip()
    return ""


def iter_documents(path: Path, since: float = 0.0, tools: bool = False):
    files = [path] if path.is_file() else sorted(path.rglob("*.jsonl"))
    for f in files:
        if f.stat().st_mtime < since:
            continue
        turns, date, title = [], "", ""
        entries, pending = [], {}
        for line in f.read_text(errors="replace").splitlines():
            try:
                d = json.loads(line)
            except ValueError:
                continue
            t = d.get("type")
            if t == "ai-title":
                title = d.get("aiTitle") or d.get("title") or title
            if t not in ("user", "assistant") or d.get("isSidechain"):
                continue
            content = (d.get("message") or {}).get("content")
            body = _text(content)
            if tools and isinstance(content, list):
                for b in content:
                    if not isinstance(b, dict):
                        continue
                    if b.get("type") == "tool_use" and (call := tool_log.call(b.get("name"), b.get("input"))):
                        pending[b.get("id")] = call
                    elif b.get("type") == "tool_result" and (p := pending.pop(b.get("tool_use_id"), None)):
                        if not b.get("is_error") and (e := tool_log.entry(*p, b.get("content"))):
                            entries.append(e)
            if not body or body.startswith(("<system-reminder>", "<command-", "<local-command", "<task-notification>", "<bash-", "[Request interrupted", "Caveat:")):
                continue
            date = date or (d.get("timestamp") or "")[:10]
            turns.append(f"**{'User' if t == 'user' else 'Assistant'}:** {body}")
        if turns:
            yield Document(source=f"claude:{f.stem}", title=title or f"{f.parent.name}/{f.stem[:8]}",
                           text="\n\n".join(turns), date=date, tags=["claude", f.parent.name], kind="chat", tools=entries)
