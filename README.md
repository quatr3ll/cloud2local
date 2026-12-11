# cloud2local

[Русская версия](README.ru.md)

Your cloud coding agents (Claude Code, Codex, OpenCode, Gemini CLI, Antigravity) already know a lot about your machines
and projects: every session is stored on your disk. `cloud2local` turns that history into a small searchable memory that
a **local** model can use offline through MCP. The sessions are enough; if you also keep notes or docs, you can add them.

```
c2l import claude          # Claude Code sessions -> cards (secrets removed, noise dropped)
c2l import codex           # also: opencode, gemini, and markdown for any notes you have
c2l build                  # SQLite: full-text index + vectors from the embedding model you chose
c2l-mcp                    # memory_search / memory_get / memory_stats for any MCP client
```

## Why

- **Your history stays yours.** Import, filtering, indexing and search run locally. Secrets are redacted before anything is
  written, and before text is sent anywhere if you use the optional LLM pass.
- **Built for a local model, not for you to browse.** The model gets a search tool and decides when to use it; results
  carry dates so it can tell a fresh fact from an old one, and the [rules template](docs/AGENTS.local.example.md) teaches it
  that a past conversation is not always the final decision.
- **Any embedding model, or none.** A local GGUF through llama.cpp, anything with an OpenAI-compatible `/v1/embeddings`
  (Ollama, LM Studio, vLLM, TEI, a cloud API), or keyword search only with no model at all. Presets cover the prompt formats
  of common models.
- **Only the conversation, in small chunks.** From chat sessions only user and assistant text is kept: tool calls and
  their output, thinking, subagent runs and system reminders are skipped (`--tools` adds short commands with their results). Chats are cut by turns and notes by headings into
  ~350-token cards; then link dumps, logs, near-empty chunks and duplicates from resumed sessions are dropped (about 3 % of
  cards on the author's recent sessions), and the import report says how many and why.
- **One memory or several.** By default everything is one index behind one tool. If parts of your history should not mix,
  such as work and personal projects, make them separate memories, each with its own search tool ([how](docs/guide.md#81-several-memories-a-separate-tool-for-each-part)).
- **Works in Russian as well as English**, and in mixed text.

What it is not: a chat UI, an agent, or a sync service. It is the memory piece between the storage your harnesses already
have and the local model you already run.

## Quick start

```sh
git clone https://github.com/quatr3ll/cloud2local && cd cloud2local
uv tool install .                 # or: pipx install .
c2l setup                         # keyword search by default; an embedding model is optional
c2l import claude --limit 5       # try on a few sessions first
c2l build && c2l search "why did we change the config format"
```

Then add `c2l-mcp` to your client, for example OpenCode:
`{ "mcp": { "memory": { "type": "local", "command": ["c2l-mcp"] } } }`.

**The full guide** — requirements, choosing an embedding model, every importer, the optional LLM pass, MCP setup for
OpenCode / LM Studio / Codex / Claude Code, rules for the model, nightly rebuilds, Docker, measuring on your own questions,
troubleshooting: [docs/guide.md](docs/guide.md).

## What the author measured

**On sessions alone:**
- Against a naive baseline: every record of the same sessions (tool calls and output, thinking, bookkeeping) indexed as
  text with the same chunker and secret redaction (`eval/naive_import.py`). Seven days of sessions; 219 questions about
  110 facts, written by another model from whole session fragments, not from the cards of either index, in the author's
  own style (25 checked by hand: one wrong answer, fixed). The naive index is about 70× larger (26,546 cards vs 382).
  Right card in the top 5 (keywords / vectors / hybrid):
  - facts stated in the conversation (88 questions): naive 42 / 53 / 60 %, c2l 63 / 65 / 66 %;
  - facts found only in tool output (131 questions): naive 17 / 45 / 47 %, c2l 1 / 2 / 3 %;
  - all 219 together: naive 27 / 48 / 52 %, c2l 26 / 27 / 28 %.

  On conversation facts c2l passed the threshold fixed in advance (+5 points) in every mode. The keyword lead is solid
  (95 % interval +7 to +34 points), the hybrid one is within noise (−6 to +17). c2l with keywords only matches the naive
  index with an embedding model. It still loses facts that exist only in command output, by design, so over all questions
  the naive index with embeddings finds about twice as many. Two caveats: about 60 % of the naive Claude Code text is
  bookkeeping (attachments, request dumps), so a tidier baseline could do better; and an earlier round with questions
  generated from the naive cards went the other way (34 conversation questions: naive 59 / 59 / 71 %, c2l 53 / 32 / 47 %).
- Importing short commands (`--tools`: the command and a result up to 1,500 characters each; longer results are dropped),
  same 219 questions: the index grows from 382 to 1,280 cards. Vectors / hybrid: facts found only in tool output go from
  2 / 2 % to 31 / 26 % (on the 80 questions not used for tuning, hybrid goes from 2.5 to 17.5 %), conversation facts stay
  at 66 / 69 % (65 / 68 % without). Thresholds fixed in advance (+10 points, at most −2, at most 5× the cards) are met.
  With keywords only it fails: commands push the conversation out (64 → 57 %) for 12 % of the tool facts. So it is off by
  default and worth turning on only with an embedding model.

**With notes added** (questions about the author's home server):
- If you have notes, add them: sessions alone answered 4 of 10 questions, with READMEs 6, with a curated notes vault 8 (top-3 search results containing a pointer to the answer).
- A short rules prompt (an earlier version of the [template](docs/AGENTS.local.example.md)) took a 35B MoE model from 23/28 to 28/28 correct answers.
- Embedding models on 42 questions (hybrid search, recall@5 / MRR): EmbeddingGemma 300M 39 / 0.841,
  Nemotron Embed 1B 41 / 0.856 (within noise, 3× larger).
- Search modes on 50 held-out questions about the notes (half are paraphrases without the note's words). The right note
  in the top 5: keywords 74 %, vectors 92 %, hybrid 84 %; a Russian question about an English note: 5/8, 8/8, 7/8.
  With a real model answering (Qwen4 35B-A3B with rules, answers checked by hand) the gap almost disappears: keywords
  44/50, hybrid 43/50, because the model rephrases and searches again on its own. Nearly all remaining misses are the model
  repeating the same call until the step limit. Embeddings help with paraphrases and cross-language questions, but
  keyword-only search is a fine start.

These are small personal sets, not a benchmark. Measure on your own questions with `eval/live_eval.py`.

## Status

Early, used daily by the author. The interfaces (card format, config file, CLI) may still change.

## License

[MIT](LICENSE)
