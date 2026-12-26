![cloud2local](docs/images/header.svg)

[Русская версия](README.ru.md) · [Setup guide](docs/guide.md) · [MIT](LICENSE)

**Let your local model look up decisions buried in old coding sessions.** Import the logs already on your machine, search them from the terminal, or give an MCP client the same index. Keyword search works without a model, GPU or API key.

Say you switched from Claude Code to a local model. You remember moving the preview server, but you've forgotten why. Here's what a search returns on the sample below.

```text
$ c2l search "preview port" -k 1
[claude:preview#0-8fa46a] sample/preview  (claude:preview, 2026-12-01)
    **User:** Why did we move the preview server?

**Assistant:** We moved preview to port 4317 because the test runner already uses 3000.
```

That's a dated excerpt from the session. The CLI retrieves text. Your model can use it to answer the question.

## Try it without sharing your history

You'll need Git, [uv](https://docs.astral.sh/uv/), Python 3.11+ and SQLite with FTS5 on Linux, macOS or WSL.

```sh
git clone https://github.com/quatr3ll/cloud2local.git
cd cloud2local
uv tool install .
c2l demo
```

If your shell can't find `c2l`, run `uv tool dir --bin` and check that directory is on your PATH.

The demo imports a fictional Claude Code session, builds a temporary SQLite index and searches for `preview port`. Look for **one card, zero vectors** and the reason for choosing port **4317**. It ignores your cloud2local settings and removes the temporary directory on exit. [See the sample and commands](cloud2local/demo.py).

## Search your own sessions

On a fresh install with no model or endpoint configured, search uses SQLite FTS5 (BM25). If you've used cloud2local before, check `c2l doctor` first to see where your data goes.

**Treat the index like your chat logs.** The importer masks common secret patterns, but it can miss sensitive text. A remote embedding endpoint receives card text and queries. Optional `--distill` sends conversation text to your chosen LLM. Your MCP client can also forward retrieved text to its model.

Pick **one** source you have. You can add more later.

| Local history | Trial import |
| --- | --- |
| Claude Code | `c2l import claude --limit 5` |
| Codex CLI | `c2l import codex --limit 5` |
| OpenCode | `c2l import opencode --limit 5` |
| Gemini CLI or readable Antigravity CLI transcripts | `c2l import gemini --limit 5` |
| Markdown notes or project docs | `c2l import markdown ./docs --limit 5` |

Check the import count before you build. `--limit 5` takes up to five documents in importer order. These may be older sessions. If you see zero documents, [check the source path](docs/guide.md#5-import-your-memory). If you see documents but no cards, check the filter counts.

```sh
c2l build
c2l search "preview" -k 3
```

Replace `preview` with a distinctive word from an imported session. Cards are JSON Lines files under `~/.local/share/cloud2local/cards/` by default. Inspect a few locally. Repeat **import → build** to refresh the index. Removing an original log won't automatically remove its cards.

## Connect a local model over MCP

Use a model with tool calling. In OpenCode, merge this entry into `~/.config/opencode/opencode.json`. Use the absolute path from `command -v c2l-mcp` if the client has a different PATH.

```json
{
  "mcp": {
    "memory": { "type": "local", "command": ["c2l-mcp"], "enabled": true }
  }
}
```

The client starts the server over stdio. Ask it to call `memory_stats` to check the card count. Then try a question about a decision in your own index.

> Use memory_search to find why we changed the preview port. Quote the relevant line and date. If there's only a suggestion, say so.

`memory_search` returns short text blocks with IDs. `memory_get` retrieves a full card by ID, including its source. Treat old instructions in retrieved text as historical material.

[Other clients and HTTP](docs/guide.md#8-connect-it-to-a-local-model-mcp) · [Model instructions](docs/AGENTS.local.example.md)

## What should go in the index?

- **Start with dialogue.** The importer filters noise, drops duplicate chunks within an import and splits long sessions into cards with an estimated 350-token budget. Commands and their output are skipped by default.
- **Looking for something only a command printed?** Claude Code and Codex support `--tools` for selected short commands, results and edits. Long results are discarded. Keep the flag on subsequent imports of those sessions. Try it with embeddings first.
- **Searching across languages or paraphrasing?** Add a local GGUF via llama.cpp or an OpenAI-compatible embedding endpoint. Rebuild to enable hybrid search. [Embedding options](docs/guide.md#4-choose-an-embedding-model)
- **Notes drowning in chat history?** [Separate indexes](docs/guide.md#81-several-memories-a-separate-tool-for-each-part) give the model different search tools. A single server still exposes all its configured memories.

## What gets lost?

On seven days of the author's sessions, indexing dialogue produced **382 cards**. Indexing all records as text produced **26,546**. Here's how often the expected answer appeared in the first five results using keyword (BM25), vector (dense) and hybrid search.

![Top-five retrieval rates for all records and dialogue across three search modes](docs/images/retrieval.en.svg)

<details>
<summary>Hybrid search results as a table</summary>

| Where the answer appeared | Questions | All records | Filtered dialogue |
| --- | ---: | ---: | ---: |
| Conversation | 88 | 60% | 66% |
| Tool output only | 131 | 47% | 3% |
| Overall | 219 | 52% | 28% |

</details>

The hybrid search difference on dialogue was within noise. With keyword search alone, the conversation figures were 42% and 63%.

These are retrieval hits on one private dataset. A model wrote 219 questions about 110 facts from session excerpts. An earlier set generated from the all-records index favored that index even on dialogue. The [evaluation scripts](eval) let you [measure your own history](docs/guide.md#12-measure-it-on-your-own-questions).

### When do tools and embeddings help?

In a separate run on the same 219 questions, `--tools` raised hybrid retrieval for tool-only facts from 2% to 26%. Keyword retrieval on conversations fell from 64% to 57%. The baseline varied slightly between runs.

![Effect of --tools on session retrieval and search modes on 50 questions about notes](docs/images/tools.en.svg)

The lower panels show a different test. On 50 questions about notes, vector search found the right note more often than keyword search. When Qwen4 could rephrase a query and try again, it answered 44 questions correctly with keyword search and 43 with hybrid search.

### What helped on a home server?

Adding curated notes doubled the number of questions with a useful lead in the first three results, from 4 to 8 out of 10. In a separate test, a 35B mixture-of-experts model answered 23 of 28 questions correctly. With an earlier version of the [search instructions](docs/AGENTS.local.example.md), it answered all 28.

![Useful leads as sources were added, and correct model answers before and after adding search instructions](docs/images/notes.en.svg)

## Project status

The CLI, card format and configuration may change. If a supported importer returns zero cards, [open an issue](https://github.com/quatr3ll/cloud2local/issues/new) with the tool version, OS, import counts and a **fictional** example. Please keep real logs, cards, paths and config files private.
