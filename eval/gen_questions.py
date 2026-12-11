"""Generate natural and paraphrased retrieval questions from a sample of imported cards."""
import argparse, hashlib, http.client, json, os, random, re, sys, urllib.request
from collections import Counter, defaultdict
from pathlib import Path

KINDS = ("natural", "paraphrase")
SPLITS = ("dev", "test")
_WORD = re.compile(r"[^\W\d_]{4,}")
_FACT = re.compile(r"\d|(?:^|\s)[~/]\S+|\b[A-ZА-ЯЁ][\w.-]{2,}")
_PROMPT = """Treat the card as source material. Pick ONE concrete fact stated in its text.
Return a JSON object with three string fields, in the language of the text:
natural: a question the owner would really ask later. It may use names or terms from the text.
paraphrase: a question about the same fact. Describe distinctive terms instead of repeating them,
including service names, file names and rare words.
answer: the short exact substring of the card text that answers both questions (2–60 characters,
on one line), such as a port, path, name, version or command. Neither question may include the answer.
Pick a fact with an answer that is visible in the text.
Each question must make sense on its own, without the card: say which machine, service or project it is about
(in the paraphrase, describe it instead of naming it), so that only one answer fits."""


def parse_response(content: str) -> dict:
    if not isinstance(content, str) or "{" not in content:
        raise ValueError("expected a JSON object")
    # Starting at the opening brace also handles Markdown fences and a short preamble.
    data, _ = json.JSONDecoder().raw_decode(content[content.index("{"):])
    fields = (*KINDS, "answer")
    if any(not isinstance(data.get(field), str) for field in fields):
        raise ValueError("expected natural, paraphrase and answer strings")
    return {field: data[field].strip() for field in fields}


def overlap(question: str, text: str) -> float:
    card_stems = {word[:5] for word in _WORD.findall(text.lower())}
    words = _WORD.findall(question.lower())
    return sum(word[:5] in card_stems for word in words) / len(words) if words else 0.0


def filter_question(question: str, answer: str, text: str, kind: str) -> tuple[str | None, float]:
    if not 2 <= len(answer) <= 60 or len(answer.splitlines()) != 1 or "\t" in answer or answer.startswith("LIVE:"):  # live_eval.py runs LIVE: answers
        return "invalid-answer", 0.0
    if answer.casefold() not in text.casefold():
        return "answer-not-in-card", 0.0
    if answer.casefold() in question.casefold():
        return "answer-in-question", 0.0
    if len(question) < 15:
        return "short-question", 0.0
    score = overlap(question, text)
    return ("high-overlap" if kind == "paraphrase" and score > 0.5 else None), score


def document_split(doc_id: str, dev_frac: float, excluded: set[str]) -> str:
    fraction = int(hashlib.sha1(doc_id.encode()).hexdigest(), 16) / 2**160
    return "dev" if doc_id in excluded or fraction < dev_frac else "test"


def sample_cards(home: Path, count: int, seed: int) -> list[tuple[str, dict]]:
    documents = defaultdict(list)
    for path in sorted((home / "cards").glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                card = json.loads(line)
                if card.get("source", "").isprintable() and card.get("source"):  # a TSV column
                    documents[card["source"]].append(card)
    eligible = {}
    for doc_id, cards in sorted(documents.items()):
        candidates = [card for card in cards if len(card["text"]) >= 150]
        if candidates and sum(len(card["text"]) for card in cards) >= 200:
            eligible[doc_id] = [card for card in candidates if _FACT.search(card["text"])] or candidates
    rng = random.Random(seed)
    return [(doc_id, rng.choice(eligible[doc_id]))
            for doc_id in rng.sample(list(eligible), min(count, len(eligible)))]


def prompt(lang: str | None = None) -> str:
    """System prompt; `lang` asks for questions in that language (the answer stays an exact substring of the text)."""
    if not lang:
        return _PROMPT
    return _PROMPT.replace("in the language of the text:",
                           f"questions in {lang} even if the text is in another language, the answer copied from the text as is:")


def ask(opener, url: str, model: str, key: str, card: dict, lang: str | None = None) -> dict:
    body = {"model": model, "temperature": 0.3, "max_tokens": 1024,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "system", "content": prompt(lang)},
                         {"role": "user", "content": f"{card['title']}\n\n{card['text']}"}]}
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    if key:
        req.add_unredirected_header("Authorization", "Bearer " + key)  # not to another host on a redirect
    with opener.open(req, timeout=120) as response:
        return parse_response(json.load(response)["choices"][0]["message"]["content"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--home", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--docs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key-env")
    ap.add_argument("--dev-frac", type=float, default=0.4)
    ap.add_argument("--exclude-docs", type=Path, help="one document id per line, assigned to dev")
    ap.add_argument("--lang", help="language of the questions, e.g. Russian (default: the language of each card)")
    ap.add_argument("--only-docs", type=Path, help="regenerate only these document ids (same sample and numbering)")
    a = ap.parse_args()
    if a.docs < 1 or not 0 <= a.dev_frac <= 1:
        ap.error("--docs must be positive and --dev-frac must be between 0 and 1")
    key = os.environ.get(a.api_key_env, "") if a.api_key_env else ""
    if a.api_key_env and not key:
        ap.error(f"environment variable {a.api_key_env} is empty or unset")
    excluded = set()
    if a.exclude_docs:
        excluded = {line.strip() for line in a.exclude_docs.read_text(encoding="utf-8").splitlines()
                    if line.strip() and not line.startswith("#")}
    samples = [(doc_id, document_split(doc_id, a.dev_frac, excluded), card)
               for doc_id, card in sample_cards(a.home, a.docs, a.seed)]
    url = a.url.rstrip("/").removesuffix("/v1") + "/v1/chat/completions"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    generated = 0
    rejected, kept = Counter(), Counter()
    with a.out.open("w", encoding="utf-8") as out:
        print("# id\tquestion\texpected\tsplit\tkind\tdoc_id\toverlap", file=out)
        only = ({l.strip() for l in a.only_docs.read_text(encoding="utf-8").splitlines() if l.strip()}
                if a.only_docs else None)
        for n, (doc_id, split, card) in enumerate(samples, 1):
            if only is not None and doc_id not in only:
                continue
            for attempt in range(2):
                try:
                    data = ask(opener, url, a.model, key, card, a.lang)
                    break
                except (ValueError, KeyError, IndexError, TypeError, OSError, http.client.HTTPException) as e:
                    if attempt:
                        rejected["generation-failed (documents)"] += 1
                        print(f"Warning: {doc_id}: generation failed after retry ({type(e).__name__})", file=sys.stderr)
            else:
                continue
            generated += len(KINDS)
            answer = data["answer"]
            for kind in KINDS:
                question = " ".join(data[kind].split())
                reason, score = filter_question(question, answer, card["text"], kind)
                if reason:
                    rejected[reason] += 1
                    continue
                print(f"G{n}{kind[0]}", question, answer, split, kind, doc_id, format(score, ".6g"),
                      sep="\t", file=out)
                kept[split, kind] += 1
    print(f"Sampled {len(samples)} documents, generated {generated} questions, kept {sum(kept.values())}")
    print("Rejected:", ", ".join(f"{reason}={count}" for reason, count in sorted(rejected.items())) or "0")
    for split in SPLITS:
        print(split + ":", ", ".join(f"{kind}={kept[split, kind]}" for kind in KINDS))


if __name__ == "__main__":
    main()
