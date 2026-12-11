"""Vocabulary for writing observations and reading both note conventions."""
import datetime as dt, re
from pathlib import Path

VOCAB = {
    "en": {
        "folder": "Observations", "updated": "updated", "date": "date",
        "type": "type", "observation": "observation", "status": "status",
        "pending": "pending", "merged": "merged", "contradicts": "contradicts",
        "reliability": "reliability", "stable": "stable", "volatile": "volatile",
        "stable_match": r"stable\b", "template": "template", "registry_headers": ("service", "name", "what"),
        "heading": "Observation", "command": "Command", "result": "Result",
        "report": "# Notes audit: {count} notes",
        "more": "- … {count} more",
        "age": "{name} — {days} days",
        "observations": "Observations pending merge", "stale": "Older than {days} days",
        "no_date": "Missing date", "no_command": "No commands or addresses in `…`",
        "short": "Shorter than 300 characters", "broken_links": "Broken [[links]]",
        "unregistered": "Registry rows missing from notes",
    },
    "ru": {
        "folder": "Наблюдения", "updated": "обновлено", "date": "дата",
        "type": "тип", "observation": "наблюдение", "status": "статус",
        "pending": "ждёт", "merged": "слито", "contradicts": "расходится-с",
        "reliability": "надёжность", "stable": "стабильная", "volatile": "быстро меняется",
        "stable_match": r"стаб", "template": "шаблон", "registry_headers": ("сервис", "имя", "что"),
        "heading": "Наблюдение", "command": "Команда", "result": "Результат",
        "report": "# Аудит заметок: {count} шт.",
        "more": "- … ещё {count}",
        "age": "{name} — {days} дн.",
        "observations": "Наблюдения ждут слияния в заметки", "stale": "Старше {days} дн.",
        "no_date": "Без даты", "no_command": "Без команд и адресов в `…`",
        "short": "Короче 300 символов", "broken_links": "Битые [[ссылки]]",
        "unregistered": "Строки реестра без упоминания в заметках",
    },
}

_FM = re.compile(r"\A---\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.S)
_FIELDS = ("updated", "date", "type", "status", "contradicts", "reliability")
_ENUMS = {
    "type": ("observation",),
    "status": ("pending", "merged"),
    "reliability": ("stable", "volatile"),
}
_FIELD_NAMES = {v[key]: key for v in VOCAB.values() for key in _FIELDS}
_FIELD_VALUES = {field: {v[value]: value for v in VOCAB.values() for value in options}
                 for field, options in _ENUMS.items()}


def output_vocab() -> dict:
    from . import config
    return VOCAB[config.SETTINGS["notes_lang"]]


def aliases(key):
    return tuple(v[key] for v in VOCAB.values())


def front_matter(text: str) -> tuple[dict, str]:
    """Read top-level scalars, normalizing known keys and values to English."""
    match = _FM.match(text)
    if not match:
        return {}, text
    fields = {}
    for line in match[1].splitlines():
        key, sep, value = line.partition(":")
        if not sep or not key or key[0].isspace():
            continue
        key = key.casefold().strip()
        key = _FIELD_NAMES.get(key, key)
        value = re.split(r"\s+#", value, maxsplit=1)[0].strip().strip("\"'")
        if key in _FIELD_VALUES:
            value = _FIELD_VALUES[key].get(value.casefold(), value)
        if key == "reliability" and any(re.match(pattern, value, re.I) for pattern in aliases("stable_match")):
            value = "stable"
        fields.setdefault(key, value)
    return fields, text[match.end():]


def note_date(fields: dict) -> dt.date | None:
    for key in ("updated", "date"):
        m = re.match(r"\d{4}-\d\d-\d\d", fields.get(key, ""))
        if m:
            try:
                return dt.date.fromisoformat(m[0])
            except ValueError:
                continue
    return None


def in_observation_folder(path: Path) -> bool:
    return any(part in aliases("folder") for part in path.parts[:-1])
