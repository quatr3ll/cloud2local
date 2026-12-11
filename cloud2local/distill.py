"""Optional LLM pass: turn raw chat text into short self-contained memory cards (decision, reason, fact, gotcha).

Provider-agnostic: any OpenAI-compatible /chat/completions endpoint (local llama-server, a gateway, a cloud API).
Secrets are redacted BEFORE the text leaves the machine (see redact.py); the endpoint only ever sees redacted text.

  C2L_LLM_URL    e.g. http://127.0.0.1:8080/v1   (required)
  C2L_LLM_MODEL  model name                       (required)
  C2L_LLM_KEY    bearer token, if the endpoint needs one

  TOML alternatives: [distill].url, model, api_key_env and window.
"""
import hashlib, json, os, re, sys, time, urllib.request
from . import config, ingest
from .chunk import chunk_markdown
from .importers import Document
from .redact import redact

WINDOW_TOKENS = config.SETTINGS["distill_window"]
MAX_CARD_CHARS = 1400

PROMPT = """You turn a chat between a user and an AI assistant into long-term memory cards.

Write ONLY facts worth remembering later: decisions and their reason, user preferences, how something is set up
(paths, ports, commands, names), problems and their fix, things that did NOT work. Skip pleasantries, narration of
steps ("reading the file..."), tool chatter and anything that is only true inside this one conversation.

Each card must be self-contained: understandable without the chat, in the language of the chat, 1-4 sentences.
Do not invent anything; if the chat has nothing worth keeping, return an empty list.
Never output secrets (passwords, tokens, keys); keep any [REDACTED:...] markers out of the card text.

Reply with JSON only, no prose: {"cards":[{"title":"short title","text":"...","tags":["..."],
"questions":["2-3 questions this card answers"]}]}"""


def call_llm(messages: list[dict]) -> str:
    base, model = config.SETTINGS["distill_url"], config.SETTINGS["distill_model"]
    if not base or not model:
        raise RuntimeError("set [distill].url and model, or C2L_LLM_URL and C2L_LLM_MODEL")
    key_env = config.SETTINGS["distill_api_key_env"]
    key = os.environ.get("C2L_LLM_KEY", os.environ.get(key_env) if key_env else None)
    if not key and key_env and "C2L_LLM_KEY" not in os.environ:
        raise RuntimeError(f"distill API key environment variable {key_env} is unset or empty")
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions", json.dumps(
        {"model": model, "messages": messages, "temperature": 0.2}).encode(), {"Content-Type": "application/json"})
    if key:
        req.add_unredirected_header("Authorization", "Bearer " + key)  # a redirect must not take the key to another host
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)["choices"][0]["message"]["content"]


def _has_secret(text: str) -> bool:
    return "[REDACTED" in text or redact(text)[1] > 0


def _strings(value) -> list[str]:
    return [s for s in value if isinstance(s, str) and not _has_secret(s)] if isinstance(value, list) else []


def parse_cards(reply: str) -> list[dict]:
    """Tolerant JSON extraction (models wrap JSON in fences/prose). Bad entries are skipped. A reply without a readable list
    is a ValueError, not "no cards": the caller would delete the cards it already has."""
    m = re.search(r"\{.*\}", reply or "", re.S)
    items = json.loads(m.group(0)).get("cards") if m else None
    if not isinstance(items, list):
        raise ValueError("the model's reply has no list of cards")
    out = []
    for c in items:
        if not isinstance(c, dict) or not str(c.get("text", "")).strip():
            continue
        text = str(c["text"]).strip()[:MAX_CARD_CHARS]
        title = str(c.get("title") or "").strip() or text[:60]
        if _has_secret(text) or _has_secret(title):
            continue  # the model echoed a secret marker or a new secret: drop the card, do not "fix" it
        out.append({"title": title, "text": text, "tags": _strings(c.get("tags"))[:6], "questions": _strings(c.get("questions"))[:4]})
    return out


def distill_document(doc: Document, call=None) -> list[dict]:
    """Return card dicts for one document. Windows of ~WINDOW_TOKENS keep each LLM call small and cheap."""
    call = call or call_llm
    doc, _ = ingest.redact_document(doc)
    cards = []
    windows = chunk_markdown(doc.text, WINDOW_TOKENS, doc.title, headings=False)
    for n, w in enumerate(windows, 1):
        t0 = time.time()
        messages = [{"role": "system", "content": PROMPT}, {"role": "user", "content": w.text}]
        try:
            got = parse_cards(call(messages))
        except ValueError:  # cut off or not JSON: ask once more, then give up on the document and keep its old cards
            got = parse_cards(call(messages))
        cards += got
        print(f"  [{doc.source}] window {n}/{len(windows)}: {len(got)} cards, {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    seen, out = set(), []
    for i, c in enumerate(cards):
        h = hashlib.sha1(" ".join(c["text"].split()).encode()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        out.append({"id": f"distill:{doc.source}#{i}-{h[:6]}", "source": doc.source, "date": doc.date,
                    "status": "unknown", "evidence": "", "keywords": [], **c, "tags": ["distilled", *doc.tags, *c["tags"]]})
    return out


def write_cards(doc: Document, cards: list[dict]) -> int:
    return ingest.save_cards("distill:" + doc.source, cards)
