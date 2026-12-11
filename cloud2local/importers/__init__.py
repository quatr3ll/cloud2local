"""Importers turn a harness's native storage into Documents. Each yields Document objects; chunking, redaction
and card writing are shared (see ingest.py). To add a harness: write `iter_documents(path, since)` and register it."""
from dataclasses import dataclass, field


@dataclass
class Document:
    source: str            # stable id of the origin, e.g. "claude:<session-id>"
    title: str
    text: str              # markdown-ish text; conversations are rendered as alternating "**User:** / **Assistant:**" turns
    date: str = ""         # YYYY-MM-DD
    tags: list[str] = field(default_factory=list)
    kind: str = "markdown"  # "markdown" (structured docs) | "chat" (turn-based, chunked by turns)
    tools: list[str] = field(default_factory=list)  # short commands with results, stored as separate cards tagged "tool"
