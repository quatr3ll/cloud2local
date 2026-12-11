"""Short shell commands and file edits from agent sessions (opt-in: `c2l import claude --tools`).

A command with a short result is often the only record of a fact: a path, a port, a setting. Long results are file reads,
listings and logs; import the files themselves instead. Entries become separate cards, so dialogue cards stay the same."""
import json
import re

from ..redact import mask_opaque

MAX_CALL = 1500     # characters; a longer command is a script
MAX_RESULT = 1500   # characters; a longer result is dropped, the command stays
_SENSITIVE = re.compile(r"(?i)\.env\b|\bid_(?:rsa|ed25519)\b|credentials|cookies|secret-tool|vault|\bshred\b|\bprintenv\b|\bpass show\b"
                        r"|\bsecrets?\b|\.pem\b|\.netrc\b|\.pgpass\b")
_WRITES = re.compile(r"\d?>(?!\s*(?:/dev/null|&))|\n|\btee\b|\bsed -i")  # with a sensitive file in the command: the command itself may hold the secret
_CODEX_WRAPPER = re.compile(r"\AScript (?:completed|running)[^\n]*(?:\n[^\n]*)?\nOutput:\n*")
_NO_OUTPUT = ("(Bash completed with no output)", "{}")


def text_of(value) -> str:
    """Text of a tool result: a string, or blocks with text."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(filter(None, map(text_of, value)))
    if isinstance(value, dict):
        return text_of(value.get("text") or value.get("content") or value.get("output") or "")
    return ""


def call(name: str, arguments) -> tuple[str, bool] | None:
    """Return (the call as text, whether its result is worth reading), or None if it is not imported."""
    a = arguments if isinstance(arguments, dict) else {}
    if name in ("Bash", "shell", "exec_command") and isinstance(cmd := a.get("command") or a.get("cmd"), (str, list)):
        cmd = cmd if isinstance(cmd, str) else " ".join(map(str, cmd))
        if _SENSITIVE.search(cmd) and _WRITES.search(cmd.strip()):
            return None
        head = f"{a['description']}\n" if isinstance(a.get("description"), str) else ""
        return f"{head}$ {cmd}", True
    if name == "exec" and isinstance(arguments, str) and "apply_patch" not in arguments:  # Codex: a script that calls tools
        if _SENSITIVE.search(arguments) and _WRITES.search(arguments.strip()):
            return None
        return f"$ {arguments}", True
    if name in ("Write", "Edit") and _SENSITIVE.search(str(a.get("file_path", ""))):
        return None
    if name == "Write" and isinstance(a.get("content"), str):
        return f"Write {a.get('file_path', '')}\n{a['content']}", False
    if name == "Edit" and isinstance(a.get("new_string"), str):
        return f"Edit {a.get('file_path', '')}\n{a['new_string']}", False
    return None


def _result(value) -> str:
    text = _CODEX_WRAPPER.sub("", text_of(value)).strip()
    if text.startswith("{"):  # Codex reports {"output": "..."}
        try:
            text = text_of(json.loads(text).get("output") or text).strip()
        except (ValueError, AttributeError):
            pass
    return "" if text in _NO_OUTPUT else text


def entry(call_text: str, read_result: bool, result) -> str | None:
    """Render a call as one paragraph (no blank lines, so the chunker keeps it together), or None if it is too long."""
    if len(call_text) > MAX_CALL:
        return None
    out = _result(result) if read_result and not _SENSITIVE.search(call_text) else ""
    if len(out) > MAX_RESULT:
        out = ""
    text = f"{call_text}\n→ {out}" if out else call_text
    return mask_opaque(re.sub(r"\n\s*\n+", "\n", text))
