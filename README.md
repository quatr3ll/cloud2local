# cloud2local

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
```

If your shell can't find `c2l`, run `uv tool dir --bin` and check that directory is on your PATH.

Paste this block as a whole. It creates one fictional Claude Code session and a separate index in a temporary directory. It leaves your normal config and index alone.

```sh
sh -ec '
d=$(mktemp -d)
export C2L_HOME="$d" C2L_CONFIG="$d/config.toml"
c2l setup --backend none --yes
mkdir "$d/sample"
cat > "$d/sample/preview.jsonl" <<EOF
{"type":"user","timestamp":"2026-12-01","message":{"content":"Why did we move the preview server?"}}
{"type":"assistant","message":{"content":"We moved preview to port 4317 because the test runner already uses 3000."}}
EOF
c2l import claude "$d/sample"
c2l build
c2l search "preview port" -k 1
'
```

Look for **one card, zero vectors** and the reason for choosing port **4317**. The temporary files stay in the directory printed by setup. The settings apply only inside the block.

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

On seven days of the author's sessions, indexing dialogue produced **382 cards**. Indexing all records as text produced **26,546**. Here's how often the expected answer appeared in the first five results with hybrid search.

| Where the answer appeared | Questions | All records | Filtered dialogue |
| --- | ---: | ---: | ---: |
| Conversation | 88 | 60% | 66% |
| Tool output only | 131 | 47% | 3% |
| Overall | 219 | 52% | 28% |

The dialogue difference was within noise. With keyword search alone, the conversation figures were 42% and 63%. On a separate run, adding `--tools` recovered some tool facts but hurt keyword retrieval on conversations.

These are retrieval hits on one private dataset. A model wrote 219 questions about 110 facts from session excerpts. An earlier set generated from the all-records index favored that index even on dialogue. The [evaluation scripts](eval) let you [measure your own history](docs/guide.md#12-measure-it-on-your-own-questions).

## Project status

The CLI, card format and configuration may change. If a supported importer returns zero cards, [open an issue](https://github.com/quatr3ll/cloud2local/issues/new) with the tool version, OS, import counts and a **fictional** example. Please keep real logs, cards, paths and config files private.
