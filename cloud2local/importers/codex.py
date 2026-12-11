"""Codex CLI rollout logs."""
import json
from pathlib import Path
from time import localtime, strftime

from . import Document, tools as tool_log


_CONTEXT_PREFIXES = (
    "# AGENTS.md instructions", "<INSTRUCTIONS>", "<user_instructions>",
    "<environment_context>", "<system-reminder>", "<permissions instructions>",
    "<collaboration_mode>", "<turn_aborted>", "<subagent_notification>",
    "<user_action>", "<skill>",
)


def iter_documents(path: Path, since: float = 0.0, tools: bool = False):
    files = [path] if path.is_file() else sorted(path.rglob("rollout-*.jsonl"))
    for file in files:
        mtime = file.stat().st_mtime
        if mtime < since:
            continue
        session_id, date, turns = file.stem, "", []
        entries, pending = [], {}
        with file.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict) or not isinstance(payload := row.get("payload"), dict):
                    continue
                if row.get("type") == "session_meta":
                    session_id = payload.get("id") or payload.get("session_id") or session_id
                    date = (payload.get("timestamp") or row.get("timestamp") or "")[:10] or date
                if tools and row.get("type") == "response_item":
                    kind, key = payload.get("type"), payload.get("call_id")
                    if kind in ("function_call", "custom_tool_call"):
                        arguments = payload.get("input") or payload.get("arguments")
                        if kind == "function_call":
                            try:
                                arguments = json.loads(arguments)
                            except (TypeError, ValueError):
                                pass
                        if call := tool_log.call(payload.get("name"), arguments):
                            pending[key] = call
                    elif kind in ("function_call_output", "custom_tool_call_output") and (p := pending.pop(key, None)):
                        if e := tool_log.entry(*p, payload.get("output")):
                            entries.append(e)
                if row.get("type") != "response_item" or payload.get("type") != "message":
                    continue
                role = payload.get("role")
                if role not in ("user", "assistant"):
                    continue
                part_type = "input_text" if role == "user" else "output_text"
                parts = []
                for part in payload.get("content") or []:
                    if not isinstance(part, dict) or part.get("type") != part_type:
                        continue
                    body = part.get("text")
                    if not isinstance(body, str) or not (body := body.strip()):
                        continue
                    if role == "user" and body.startswith(_CONTEXT_PREFIXES):
                        continue
                    parts.append(body)
                if parts:
                    date = date or (row.get("timestamp") or "")[:10]
                    turns.append(f"**{role.title()}:** " + "\n".join(parts))
        if turns:
            yield Document(source=f"codex:{session_id}", title=f"Codex {session_id}",
                           text="\n\n".join(turns), date=date or strftime("%Y-%m-%d", localtime(mtime)),
                           tags=["codex"], kind="chat", tools=entries)
