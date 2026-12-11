# Running cloud2local on your own machine

[Русская версия](guide.ru.md)

This is the complete guide: from an empty machine to a local model that answers questions from your past
Claude Code / Codex / OpenCode / Gemini sessions (and notes, if you keep any), offline. Every step has a "check" line:
if the check passes, go on.

- [1. How it works](#1-how-it-works)
- [2. Requirements](#2-requirements)
- [3. Install](#3-install)
- [4. Choose an embedding model](#4-choose-an-embedding-model)
- [5. Import your memory](#5-import-your-memory)
- [6. Optional: distill chats into cards with an LLM](#6-optional-distill-chats-into-cards-with-an-llm)
- [7. Build the index and search](#7-build-the-index-and-search)
- [8. Connect it to a local model (MCP)](#8-connect-it-to-a-local-model-mcp)
  - [8.1 Several memories: a separate tool for each part](#81-several-memories-a-separate-tool-for-each-part)
- [9. Rules for the model](#9-rules-for-the-model)
- [10. Keep it fresh](#10-keep-it-fresh)
- [11. Run it on a server (Docker)](#11-run-it-on-a-server-docker)
- [12. Measure it on your own questions](#12-measure-it-on-your-own-questions)
- [13. Troubleshooting](#13-troubleshooting)
- [14. Privacy and security](#14-privacy-and-security)
- [Reference: settings](#reference-settings)

## 1. How it works

```
 harness storage            cards                    index                   your local model
 ~/.claude/projects   ┐                                                     (llama.cpp, Ollama,
 ~/.codex/sessions    ├─ c2l import ─> ~/.local/share/ ─ c2l build ─> index.sqlite ─ c2l-mcp ─> LM Studio, OpenCode…)
 opencode.db, ~/.gemini│   (redact, chunk,  cloud2local/      (FTS5 + vectors)   memory_search tool
 notes (*.md)         ┘    drop noise)      cards/*.jsonl
```

1. **Import** reads what your harnesses already store on disk, keeps only the readable dialogue (no tool output by default,
   no thinking), removes secrets, cuts text into short chunks ("cards") and drops noise: link lists, logs, near-empty
   chunks, duplicates from resumed sessions. Nothing leaves the machine.
2. **Build** puts the cards into one SQLite file: a full-text index (BM25) and, if you chose an embedding model, vectors.
3. **Search** is hybrid: keyword search and vector search, merged (reciprocal rank fusion), with a small bonus for fresh cards
   and a penalty for cards marked as superseded. Without an embedding model it is keyword search only.
4. **MCP server** gives the local model three tools: `memory_search`, `memory_get`, `memory_stats`. The model decides when to
   search; nothing is pasted into the prompt behind its back.

All your data lives in `C2L_HOME` (default `~/.local/share/cloud2local`), never in the repository.

## 2. Requirements

| What | Needed for | Notes |
|---|---|---|
| Linux or macOS, Python 3.11+ | everything | Windows: use WSL |
| [uv](https://docs.astral.sh/uv/) or pipx | install | plain `pip` in a venv works too |
| Disk for cards and index | the index | ~4–5 MB per 1 000 cards with 768-dim vectors |
| An embedding model | vector search | optional, see section 4 |
| A local LLM with tool calling | using the memory | any OpenAI-compatible server; see section 8 |

Hardware for embeddings, from the author's setup with EmbeddingGemma 300M (Q8, ~330 MB): a full rebuild took about
10 minutes on an old 4-core CPU (i5-4430S, no GPU) and 12–30 seconds on a desktop GPU.
Rebuilds after that are incremental: unchanged cards reuse their vectors (seconds). Search itself needs one embedding
of the query: milliseconds on any CPU.

## 3. Install

```sh
git clone https://github.com/quatr3ll/cloud2local
cd cloud2local
uv tool install .          # or: pipx install .
```

This puts two commands on your PATH: `c2l` (import, build, search, setup) and `c2l-mcp` (the MCP server).

Check: `c2l --help` prints the list of commands.

Development install instead: `uv sync` and run commands as `uv run c2l ...`; tests: `uv run python -m unittest discover -s tests`.

## 4. Choose an embedding model

An embedding model turns text into vectors so search finds cards by meaning ("how did I back up the server" finds a card
about `restic`), not only by shared words. It is optional: without one, search is keyword-only (SQLite FTS5 / BM25),
which already works well for names, ports, paths and commands.

The easiest way is the wizard:

```sh
c2l setup
```

It asks for a backend, a preset and the model, sends one test request (prints the vector size and latency) and writes
`~/.config/cloud2local/config.toml`. Everything can be given as flags instead: `--backend`, `--preset`, `--model`,
`--url`, `--api-key-env`, `--doc-prefix`, `--query-prefix`, `--yes` (no questions), `--force` (overwrite the config).

### 4.1 Pick a backend

| Backend | When | What you need |
|---|---|---|
| `none` | start here, or for keyword search only | nothing |
| `llama` | you have a GGUF file and want c2l to manage the server | `llama-server` from [llama.cpp](https://github.com/ggml-org/llama.cpp) on PATH (or `embed.llama_server`) |
| `openai` | you already run something that serves embeddings | any OpenAI-compatible `/v1/embeddings`: Ollama, LM Studio, vLLM, Hugging Face TEI, llama.cpp server, Infinity, a cloud API |

**No model:**
```sh
c2l setup --backend none --yes
```

**A GGUF with llama.cpp** (c2l starts `llama-server` on `127.0.0.1:8791` when it needs it and leaves it running):
```sh
c2l setup --backend llama --preset embeddinggemma --model ~/models/embeddinggemma-300M-Q8_0.gguf --yes
```
The server runs on CPU by default; to use a GPU set `gpu_layers = 99` under `[embed]` in the config.
Its log is `~/.cache/cloud2local-llama.log`.

**Ollama:**
```sh
ollama pull bge-m3
c2l setup --backend openai --url http://127.0.0.1:11434 --model bge-m3 --preset bge-m3 --yes
```

**LM Studio:** load an embedding model, start the server (Developer tab), use the model id it shows:
```sh
c2l setup --backend openai --url http://127.0.0.1:1234 --model <model id> --preset <matching preset> --yes
```

**vLLM, TEI, Infinity, another llama.cpp server:** the same, with that server's URL and model name. The URL may end with
`/v1` or not.

**A cloud API** (the card text, already redacted, is sent to the provider when you build and the query when you search):
```sh
export OPENAI_API_KEY=...
c2l setup --backend openai --url https://api.openai.com --model text-embedding-3-small --preset none --api-key-env OPENAI_API_KEY --yes
```
The config stores only the *name* of the variable that holds the key, never the key.

### 4.2 Pick a model and its preset

Many embedding models expect a fixed prefix on documents and queries (`query: `, `search_document: `, an instruction…).
Wrong or missing prefixes quietly cost a lot of recall: in the author's test Nemotron Embed without its prefixes fell apart.
A preset sets both prefixes for a known model; `c2l presets` lists them with the model card each one comes from.

| Preset | Models | Size | Languages | Notes |
|---|---|---|---|---|
| `embeddinggemma` | EmbeddingGemma 300M | 300M, 768 dims | 100+ | default for `llama`; small, good on Russian in the author's tests; Ollama: `embeddinggemma` |
| `bge-m3` | BGE-M3 | 568M, 1024 dims | 100+ | no prefixes; long context; Ollama: `bge-m3` |
| `multilingual-e5` | multilingual-e5-small / base / large | 118M–560M | 100 | `query: ` / `passage: ` |
| `e5` | e5-*-v2 (English) | 33M–335M | English | |
| `qwen3-embedding` | Qwen3-Embedding 0.6B / 4B / 8B | 0.6B–8B | 100+ | instruction on queries only; strong but larger; Ollama: `qwen3-embedding` |
| `snowflake-arctic-embed-l-v2` | Snowflake Arctic Embed L v2.0 | 568M, 1024 dims | multilingual | Ollama: `snowflake-arctic-embed2` |
| `nomic-embed-text-v1.5` | Nomic Embed Text v1.5 | 137M, 768 dims | mostly English | Ollama: `nomic-embed-text` |
| `mxbai-embed-large` | mxbai-embed-large-v1 | 335M, 1024 dims | English | Ollama: `mxbai-embed-large` |
| `nemotron-embed` | NVIDIA Nemotron Embed 1B | 1B | multilingual | title template not verified against the model card |
| `none` | anything else | | | no prefixes; set your own |

For a model without a preset, read its model card and set the prefixes yourself (the document prefix may contain `{title}`,
the card's heading path):
```sh
c2l setup --backend openai --url http://127.0.0.1:11434 --model my-model --preset none \
  --doc-prefix 'passage: ' --query-prefix 'query: ' --yes
```

How to choose:
- **Your language first.** If your history is not only English, take a multilingual model. For Russian the author's
  numbers favour EmbeddingGemma; for some smaller languages BGE-M3 did better.
- **Small is fine.** Cards are short. A 300M model on a CPU is enough for a personal index; on 42 questions a 3× larger model
  found one or two answers more, within noise.
- **Measure on your own questions** (section 12) before believing any table, including this one.

### 4.3 Changing the model later

The index remembers which model and document prefix made its vectors. After changing either, run `c2l build`:
vectors are recomputed for every card (the old ones do not fit the new model). Until then, hybrid search falls back to
keyword search and prints a warning; `c2l doctor` shows the reason. `c2l build --reembed` forces a full recompute
even when nothing changed.

The vector cache does not depend on *where* the model runs: an index built on a GPU machine with a local GGUF and searched on a
server where the same GGUF runs in a container stays valid.

Check: `c2l doctor` shows the backend, model, where each setting came from, and `Embedding endpoint: ... (N dimensions in X ms)`.

## 5. Import your memory

One command per source. Each harness has a default path; pass a path to override it.

| Source | Command | Default path |
|---|---|---|
| Claude Code sessions | `c2l import claude` | `~/.claude/projects` |
| Claude Code memory / any notes, docs, Obsidian vault | `c2l import markdown <dir>` | current directory |
| Codex CLI | `c2l import codex` | `~/.codex/sessions` |
| OpenCode | `c2l import opencode` | `~/.local/share/opencode/opencode.db` |
| Gemini CLI and Antigravity CLI | `c2l import gemini` | `~/.gemini` |

Useful flags:
- `--tools` — for Claude Code and Codex: also import short commands with their results and small file edits, as separate
  cards (about 3× more cards). Use it only with an embedding model; with keyword search the commands crowd out the dialogue.
  Results of commands that touch `.env`, keys or vaults are dropped, as are edits of such files; hashes and random strings are
  masked. Pass the flag on every import: without it a re-import removes these cards.
- `--since-days 30` — only sources changed in the last 30 days.
- `--exclude <substring>` — skip sources whose id contains it, and remove what was imported from them before. Use it for the
  session you are in right now, otherwise the index will mostly contain your questions about the index.
- `--chunk-tokens 350` — chunk size (default 350 estimated tokens). Short chunks retrieve better than long ones;
  try 200–500 for chats, more for well-structured notes.
- `--no-filter` — keep every chunk, including noise and duplicates. Chunk sizing and secret redaction still apply.
- `--limit 5` — stop after 5 documents: a cheap trial run to look at the cards before importing everything.

The report at the end shows what happened:

```
412 documents -> 5873 cards in ~/.local/share/cloud2local/cards (17 secrets redacted). Next: c2l build
dropped/merged: duplicate=901, link-list=44, log-or-table=210, merged-short=1302, too-little-text=388
```

Cards are plain JSON lines, one file per source document, in `C2L_HOME/cards/`. Re-importing a source overwrites its
file, so running the same import again is safe. Read a few: if they contain things that should not be searchable,
exclude those sources or remove the files.

Sessions are enough to start. One habit makes them much easier to find later: c2l keeps what you and the agent *said*, not
what the tools printed, so let the agent finish a task with a short summary in plain words (what was decided, the paths,
the command that worked). And import regularly: Claude Code deletes old sessions (after 30 days by default), the cards stay.

If you also keep notes, they work best when each note is about one thing, has a date and gives a command to check live state
(see section 10). In the author's measurements good notes helped more than any search setting:
on 10 questions about a home server, raw chat history alone answered 4, adding READMEs 6, adding a curated notes vault 8.

Check: `ls ~/.local/share/cloud2local/cards | wc -l` is more than zero.

## 6. Optional: distill chats into cards with an LLM

Raw chat chunks are noisy. `--distill` asks an LLM to rewrite each conversation window into short self-contained cards
(decisions and their reasons, how things are set up, what did not work):

```sh
export C2L_LLM_URL=http://127.0.0.1:8080/v1   # any OpenAI-compatible /chat/completions
export C2L_LLM_MODEL=<model name>
export C2L_LLM_KEY=...                         # only if the endpoint needs a key
c2l import claude --distill --limit 3          # look at the result first
```

- Secrets are removed **before** text is sent, so a cloud endpoint only sees redacted text. Still: a cloud LLM sees your
  conversations. Use a local one if that matters.
- Cost: one request per ~2 500-token window (`C2L_DISTILL_WINDOW`). A 35B MoE model on one consumer GPU does a window
  in about 50 seconds; a full history is an overnight job.
- One failed document does not stop the run: the failure is printed, and the document's earlier cards stay.

## 7. Build the index and search

```sh
c2l build
c2l search "why did we change the config format" -k 5
```

`build` prints how many vectors were computed and how many were reused from the previous index. Run it after every import.

Check: `search` prints cards with titles, sources and dates.

## 8. Connect it to a local model (MCP)

The server speaks MCP over stdio (default: the client starts it) or streamable HTTP (one server for several clients or machines).

**stdio** — the client runs `c2l-mcp` itself. The examples assume `c2l-mcp` is on PATH; otherwise give the full path
(`which c2l-mcp`). Environment variables such as `C2L_HOME` can be set in the client's `env` block.

OpenCode (`~/.config/opencode/opencode.json`):
```json
{ "mcp": { "memory": { "type": "local", "command": ["c2l-mcp"], "enabled": true } } }
```

LM Studio (Program → Install → Edit `mcp.json`), and other clients that use the `mcpServers` format:
```json
{ "mcpServers": { "memory": { "command": "c2l-mcp" } } }
```

Codex CLI (`~/.codex/config.toml`):
```toml
[mcp_servers.memory]
command = "c2l-mcp"
```

Claude Code: `claude mcp add memory -- c2l-mcp`

**HTTP** — run the server once, connect clients by URL:

```sh
export C2L_MCP_TOKEN=$(openssl rand -hex 24)     # required for anything but 127.0.0.1
c2l-mcp --http --host 127.0.0.1 --port 8894
```

- Endpoint: `http://<host>:8894/mcp`, header `Authorization: Bearer <token>`. `/health` answers without a token.
- Listening on a LAN address refuses to start without `C2L_MCP_TOKEN`.
- Behind a LAN address or a reverse proxy, also set `C2L_ALLOWED_HOSTS=192.168.1.10:8894` (comma-separated
  `host:port` values the clients use). The MCP library rejects other `Host` headers to prevent DNS rebinding;
  the symptom is HTTP 421 "Invalid Host header".
- The server notices a rebuilt index by file time and reloads it; no restart needed.

OpenCode, remote:
```json
{ "mcp": { "memory": { "type": "remote", "url": "http://192.168.1.10:8894/mcp",
  "headers": { "Authorization": "Bearer {env:C2L_MCP_TOKEN}" } } } }
```

Codex CLI, remote:
```toml
[mcp_servers.memory]
url = "http://192.168.1.10:8894/mcp"
bearer_token_env_var = "C2L_MCP_TOKEN"
```

Claude Code, remote: `claude mcp add --transport http memory http://192.168.1.10:8894/mcp --header "Authorization: Bearer $C2L_MCP_TOKEN"`

If your client has no MCP support (plain chat UIs, scripts), you can still give the model a `memory_search` function and
answer its calls with `c2l search` or by importing `cloud2local.search.Index` — `eval/live_eval.py` is a complete
example of such a tool loop against any OpenAI-compatible server.

Check: ask the model something only your past sessions know, and look at its tool calls: it should call `memory_search` first.

The model needs reliable tool calling. In the author's tests a 35B MoE model (3B active) used the tools well;
a 12B dense model called them correctly but combined the results poorly.

### 8.1 Several memories: a separate tool for each part

**You probably need only one.** By default everything goes into one index behind one tool, `memory_search`, and for a
history of sessions that is right: skip this section. Add a memory when a part of your data answers a different kind of
question, or when one part drowns another:

| You have | Memories | Tools the model sees |
|---|---|---|
| sessions of any harnesses | `main` | `memory_search` |
| work and personal projects that should not mix | `main` for one, `work` for the other | `memory_search`, `work_search` |
| sessions, and also curated notes or docs | sessions in `main`, notes in `notes` | `memory_search`, `notes_search` |

The last case is measured: on 79 questions about the author's notes, the right note was in the top 5 55 times when the notes
had their own index, and 46 times when they shared it with a month of sessions (762 cards of notes, 3,134 of sessions).

Each memory is a separate index with its own search tool:

1. **Describe the new memory** in `config.toml`. The name becomes the tool `<name>_search`. The description is all the model
   sees when it chooses, so say what is inside *and when to use it*. `main` exists anyway; describe it too if that helps.
   ```toml
   [memory.main]
   description = "Past agent sessions on personal projects: decisions, commands, how something was done."

   [memory.work]
   description = "Past agent sessions on work projects (the shop backend and its admin panel). Use it for any question about work."
   ```
2. **Fill and build it.** `--memory` goes before the command; without it commands work on `main`. Examples for the cases above:
   ```sh
   # work: Claude Code keeps one folder per project, named after its path
   for d in ~/.claude/projects/*-work-*; do c2l --memory work import claude "$d"; done
   # or notes:
   c2l --memory notes import markdown ~/notes

   c2l --memory work build
   c2l --memory work search "why did we drop the old payment API"
   ```
   What you have already imported into `main` stays there. To move a part out, delete its files in `C2L_HOME/cards/` and run
   `c2l build`; from then on import into `main` only the folders that belong there.
3. **Restart the MCP server** and reconnect the client: one `c2l-mcp` serves all memories. `c2l doctor` lists them.
4. **Tell the model which to use** in its rules (section 9). The template has a line for this.

Extra memories live in `C2L_HOME/memories/<name>/`. Keep to two or three: the more similar tools, the more often a small model
picks the wrong one. In Docker, put the file at `/data/config.toml`, set `C2L_CONFIG=/data/config.toml` for `c2l` and `reindex`,
and add the `c2l --memory …` lines to `reindex.sh`.

A search returns 5 cards. A large memory of raw sessions needs more, because near-duplicates crowd the answer out: with 9,300
session cards, the answer was among the first 5 on 57 of 113 questions and among the first 15 on 75. Set it per memory (1–30):

```toml
[memory.sessions]
description = "..."
results = 15
```

Check: ask one question per memory and look at the tool calls. If the model picks the wrong tool, rewrite the description first.

## 9. Rules for the model

A short system prompt changes the results more than any search setting. Start from
[`docs/AGENTS.local.example.md`](AGENTS.local.example.md): search first, read the dates, treat a past conversation as
evidence and not as the final word, never invent what is not there. Optional blocks cover notes and live checks on machines.
Put your edited copy where your harness reads instructions (`AGENTS.md`, a system prompt, an LM Studio preset).

## 10. Keep it fresh

Memory is a snapshot; projects change. The first habit is for everyone, the other two only if you keep notes:

1. **Re-import on a timer.** Example systemd user units (`~/.config/systemd/user/`):

   `c2l-reindex.service`
   ```ini
   [Unit]
   Description=cloud2local: re-import and rebuild

   [Service]
   Type=oneshot
   ExecStart=/bin/sh -c 'c2l import claude --since-days 2 && c2l import codex --since-days 2 && c2l build'
   ```
   `c2l-reindex.timer`
   ```ini
   [Unit]
   Description=cloud2local nightly rebuild

   [Timer]
   OnCalendar=*-*-* 03:30
   Persistent=true

   [Install]
   WantedBy=timers.target
   ```
   `systemctl --user daemon-reload && systemctl --user enable --now c2l-reindex.timer`

   With a `--since-days` window only recent sources are re-read; old cards stay as they are.
   For a full refresh delete `C2L_HOME/cards` first (vectors of unchanged text are still reused).

2. **Notes with dates and commands.** A note that says "port 2222, check: `ss -ltn`" lets the model answer from the note and
   verify when it matters. `c2l audit <notes dir>` lists notes without a date, stale notes, notes without a command,
   broken links and pending observations; `--fail` makes it usable in a timer or CI.

3. **Observations instead of edits.** When a live check disagrees with a note, the model records it with `c2l observe`
   next to the notes (it never edits the notes themselves). Observations are indexed and rank above the note they
   contradict until someone merges them (set `status: merged` in the observation; the next import then removes it from the index).

   Note conventions (front matter of notes and observations):
   ```yaml
   ---
   updated: 2026-12-09          # or date:
   reliability: stable          # or volatile: a volatile note is always checked live
   ---
   ```
   Observations go to `<notes>/Observations/` with `type: observation`, `status: pending | merged`, `contradicts: "[[note]]"`.
   Russian equivalents (`обновлено`, `надёжность: стабильная | быстро меняется`, `Наблюдения/`, `тип: наблюдение`,
   `статус: ждёт | слито`, `расходится-с`) are always understood; `[notes] lang = "ru"` (or `C2L_NOTES_LANG=ru`) makes
   `observe` and `audit` write in Russian too.

## 11. Run it on a server (Docker)

`deploy/docker/` has a Dockerfile and an example compose file with three services: `embed` (llama.cpp server with your
GGUF), `c2l` (the MCP server over HTTP) and `reindex` (a one-shot job that imports every folder mounted under `/sources`
as markdown and rebuilds).

```sh
cd deploy/docker
cp compose.example.yaml compose.yaml
cp .env.example .env                      # set C2L_MCP_TOKEN (openssl rand -hex 32), and C2L_EMBED_FILE if not EmbeddingGemma
mkdir -p models data && cp ~/models/<your>.gguf models/
# edit compose.yaml: pin the llama.cpp image by digest, mount your notes under /sources
docker compose up -d embed c2l
docker compose run --rm reindex           # first index; then run it from cron or a systemd timer
curl -s http://127.0.0.1:8894/health      # ok
```

To expose it on the LAN, change the port mapping to the host's address and set `C2L_ALLOWED_HOSTS` to the same `host:port`.
Do not expose it to the internet without a reverse proxy with TLS.

## 12. Measure it on your own questions

Search settings are worth changing only if they help on *your* questions. Run these commands from the repository folder, and keep
questions and results outside it (`~/my-eval` below): they contain your history. Without an embedding model add `--search bm25`
to `live_eval.py` and `--modes bm25` to `retrieval_eval.py`.

- `eval/live_eval.py` runs a real model with `memory_search` and an allow-list of read-only commands over a list of your
  questions and checks the answers. Copy `eval/eval.example.toml` and `eval/questions.example.tsv` to a folder outside the
  repository, write 20–30 questions you actually ask, and run
  `uv run python eval/live_eval.py rules --config ~/my-eval/eval.toml`. Mode `plain` uses a one-line prompt instead of your rules,
  which shows what the rules are worth.
- Questions with `LIVE:<host>:<command>` as the expected answer are checked against the command's real output, and the model
  must have run a command itself. These commands run as you, without the allow-list: use only a questions file you have read.

### Compare retrieval settings

- Generate natural and paraphrased questions with document-level dev/test splits using an OpenAI-compatible chat endpoint.
  `uv run python eval/gen_questions.py --home ~/.local/share/cloud2local --out ~/my-eval/questions.tsv --docs 50 --seed 1 --url http://127.0.0.1:8080 --model MODEL`
- Compare raw and cleaned imports across chunk sizes and search modes using your usual embedding settings.
  `uv run python eval/retrieval_eval.py --sources ~/notes --questions ~/my-eval/questions.tsv --work ~/my-eval/work --out ~/my-eval/report.md`
- The report shows dev-selected chunk sizes, held-out test scores and paired comparisons. The companion JSON records individual ranks.
- Against a naive baseline (every session record as text, no filtering) for Claude Code and Codex sessions:
  `uv run python eval/retrieval_eval.py --sources claude: codex: --since-days 7 --states naive,raw,cleaned --chunks 350 --questions ~/my-eval/questions.tsv --work ~/my-eval/work --out ~/my-eval/report.md`
  The report then splits questions by where the answer is: in the conversation or only in tool output.

## 13. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `c2l build` hangs or fails on embeddings | `c2l doctor` shows which endpoint is used and whether it answers. For the auto-started llama-server, the log is `~/.cache/cloud2local-llama.log`. |
| Search returns nothing useful | Look at the cards (`C2L_HOME/cards/*.jsonl`): if the answer is not in any card, no search will find it. Import the notes or READMEs that hold it. |
| Wrong language matches / poor recall in your language | Pick a multilingual embedding model (section 4) and rebuild. |
| The model answers without calling `memory_search` | Add the rules (section 9); check the client really lists the tools; some small models need "use tools" in the prompt. |
| HTTP 401 from `/mcp` | Wrong or missing `Authorization: Bearer` token. |
| HTTP 421 "Invalid Host header" | Add the address the client uses to `C2L_ALLOWED_HOSTS`. |
| `refusing to listen on a non-loopback address` | Set `C2L_MCP_TOKEN`. |
| The index contains your current session | Import with `--exclude <session id>` and rebuild: its cards are removed. |

## 14. Privacy and security

- Import, build, search and the MCP server run locally and make no network requests, except to the embedding endpoint you
  configure (local by default) and, with `--distill`, the LLM endpoint you configure.
- The secret filter (`cloud2local/redact.py`) removes private keys, JWTs, common API token formats, passwords in URLs,
  bearer tokens and `password=`/`token:`-style assignments before anything is written or sent. It is a pattern list, not a
  guarantee: read some cards before sharing an index or pointing a cloud LLM at your history.
- The cards and the index contain your conversations. Treat `C2L_HOME` like the harness folders it was made from.
- Give the HTTP server a token, keep it on loopback or LAN, and set `C2L_ALLOWED_HOSTS` deliberately.

## Reference: settings

Settings come from environment variables, then the config file (`$C2L_CONFIG`, default
`~/.config/cloud2local/config.toml`), then built-in defaults. `c2l doctor` prints every effective value and where it came from.

```toml
home = "~/.local/share/cloud2local"   # cards and index

[embed]
backend = "llama"            # llama | openai | none; unset: openai with url, llama with model, else none
preset = "embeddinggemma"    # c2l presets
model = "~/models/embeddinggemma/embeddinggemma-300M-Q8_0.gguf"   # GGUF path (llama) or model id (openai)
# url = "http://127.0.0.1:11434"   # openai backend; with or without /v1
# api_key_env = "OPENAI_API_KEY"   # name of the variable holding the key
# doc_prefix = "passage: "         # overrides the preset; may contain {title}
# query_prefix = "query: "
# id = "my-embedder-v1"            # model id recorded in the index (default: file name / model name)
batch = 16
ctx = 2048                   # llama backend
gpu_layers = 0               # llama backend; 99 = everything on the GPU
port = 8791                  # llama backend
llama_server = "llama-server"

[index]
chunk_tokens = 350

[notes]
lang = "en"                  # en | ru: language of observations and audit reports

[distill]
# url = "http://127.0.0.1:8080/v1"
# model = "local-chat-model"
# api_key_env = "DISTILL_API_KEY"
window = 2500

# [memory.sessions]          # an extra memory with its own tool, sessions_search; see section 8.1
# description = "..."
# results = 5                # cards per search, 1 to 30
```

| Variable | Setting / meaning |
|---|---|
| `C2L_CONFIG` | config file path |
| `C2L_HOME` | `home` |
| `C2L_MODEL` | `embed.model` |
| `C2L_EMBED_URL` | `embed.url`; without an explicit `backend` it means `openai` |
| `C2L_EMBED_ID` | `embed.id` |
| `C2L_EMBED_PORT` | `embed.port` |
| `C2L_DOC_PREFIX`, `C2L_QUERY_PREFIX` | `embed.doc_prefix`, `embed.query_prefix` |
| `LLAMA_SERVER` | `embed.llama_server` |
| `C2L_CHUNK_TOKENS` | `index.chunk_tokens` |
| `C2L_NOTES_LANG` | `notes.lang` |
| `C2L_LLM_URL`, `C2L_LLM_MODEL` | `distill.url`, `distill.model` |
| `C2L_LLM_KEY` | the distill key itself (wins over `distill.api_key_env`) |
| `C2L_DISTILL_WINDOW` | `distill.window` |
| `C2L_MCP_TOKEN` | bearer token for `c2l-mcp --http` (required off loopback) |
| `C2L_ALLOWED_HOSTS` | extra `host:port` values accepted by the HTTP server |
