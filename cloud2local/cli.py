import argparse, importlib, os, sys, time
from pathlib import Path
from .presets import BACKENDS, PRESETS
from .redact import redact

DEFAULT_PATHS = {
    "claude": "~/.claude/projects",
    "markdown": ".",
    "codex": "~/.codex/sessions",
    "opencode": "~/.local/share/opencode/opencode.db",
    "gemini": "~/.gemini",
}


def _positive(value: str) -> int:
    if not value.isdecimal() or int(value) < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return int(value)


def cmd_import(a) -> None:
    from . import config, ingest

    mod = importlib.import_module(f"cloud2local.importers.{a.harness}")
    path = Path(os.path.expanduser(a.path or DEFAULT_PATHS[a.harness]))
    if not path.exists():  # not an error: a timer may import several harnesses, one of them not installed
        print(f"c2l: {path} does not exist, nothing to import from {a.harness}", file=sys.stderr)
    since = time.time() - a.since_days * 86400 if a.since_days else 0.0
    docs = cards = secrets = 0
    stats: dict = {}; seen: set = set()
    if a.distill:
        from . import distill
    if a.tools and (a.harness not in ("claude", "codex") or a.distill):
        raise SystemExit("c2l: --tools works with claude and codex, without --distill")
    for d in mod.iter_documents(path, since, **({"tools": True} if a.tools else {})):
        if any(x and x in d.source for x in a.exclude):  # e.g. the live session, which would just find its own questions
            ingest.forget(d.source)
            continue
        if a.limit and docs >= a.limit:
            break
        if a.distill:  # LLM pass: redaction happens inside, before the text leaves the machine
            try:
                n, s = distill.write_cards(d, distill.distill_document(d)), 0
            except Exception as e:  # one bad document must not kill a long unattended run
                print(f"  [{redact(d.source)[0]}] FAILED: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
                n, s = 0, 0
        else:
            n, s = ingest.write_document(d, a.chunk_tokens, stats, seen, no_filter=a.no_filter)
        docs += 1; cards += n; secrets += s
    mem_flag = "" if a.memory == "main" else f"--memory {a.memory} "
    if docs == 0:
        print(f"0 documents -> 0 cards in {config.CARDS_DIR}. No sessions found; check the source path or --since-days.")
    elif cards == 0:
        print(f"{docs} documents -> 0 cards in {config.CARDS_DIR} ({secrets} secrets redacted). All chunks were filtered out.")
    else:
        print(f"{docs} documents -> {cards} cards in {config.CARDS_DIR} ({secrets} secrets redacted). Next: c2l {mem_flag}build")
    if a.no_filter:
        stats.update(dict.fromkeys(("duplicate", "link-list", "log-or-table", "merged", "too-little-text"), 0))
    if stats:
        print("dropped/merged:", ", ".join(f"{k}={v}" for k, v in sorted(stats.items())))


def main() -> None:
    ap = argparse.ArgumentParser(prog="c2l", description="cloud harness memory -> local searchable memory")
    ap.add_argument("--memory", default="main", metavar="NAME",
                    help="which memory to import into, build or search (defined as [memory.NAME] in the config)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="import and search a fictional session in a temporary offline index")
    i = sub.add_parser("import", help="export a harness's storage into cards")
    i.add_argument("harness", choices=DEFAULT_PATHS)
    i.add_argument("path", nargs="?", help="source dir/file (default depends on harness)")
    i.add_argument("--since-days", type=float, default=0, help="only sources updated in the last N days")
    i.add_argument("--chunk-tokens", type=_positive, metavar="N", default=None, help="chunk budget (default from config, otherwise 350)")
    pipeline = i.add_mutually_exclusive_group()
    pipeline.add_argument("--no-filter", action="store_true", help="keep every chunk after secret redaction")
    pipeline.add_argument("--distill", action="store_true", help="LLM pass: write short memory cards instead of raw chunks "
                   "(uses [distill] settings or C2L_LLM_URL and C2L_LLM_MODEL; text is redacted before it is sent)")
    i.add_argument("--exclude", action="append", default=[], metavar="SUBSTR",
                   help="skip documents whose source id contains SUBSTR and remove their cards (repeatable; use for the current session)")
    i.add_argument("--tools", action="store_true",
                   help="claude, codex: also import short commands with their results and small file edits, as separate cards")
    i.add_argument("--limit", type=int, default=0, help="stop after N documents (cheap trial runs)")
    au = sub.add_parser("audit", help="check a notes vault for drift (no LLM): missing dates, stale notes, no commands, broken links")
    au.add_argument("vault"); au.add_argument("--stale-days", type=int, default=7)
    au.add_argument("--registry", help="markdown file with a service table (e.g. the server README): rows with no note are reported")
    au.add_argument("--fail", action="store_true", help="exit 1 if anything is found (for timers/CI)")
    ob = sub.add_parser("observe", help="record a live check next to the notes (never edits notes): command + result + which note it disagrees with")
    ob.add_argument("vault"); ob.add_argument("--note", required=True, help="name of the note the result disagrees with / confirms")
    ob.add_argument("--cmd", required=True, dest="cmd_"); ob.add_argument("--result", help="output (default: read stdin)")
    ob.add_argument("--summary", default="", help="one line: what differs")
    build = sub.add_parser("build", help="build the index")
    build.add_argument("--reembed", action="store_true", help="recompute every embedding")
    setup = sub.add_parser("setup", help="configure and test embeddings")
    setup.add_argument("--backend", choices=BACKENDS)
    setup.add_argument("--preset", choices=PRESETS)
    for flag in ("model", "url", "api-key-env", "doc-prefix", "query-prefix"):
        setup.add_argument("--" + flag)
    setup.add_argument("--yes", action="store_true", help="use flags and defaults without prompting")
    setup.add_argument("--force", action="store_true", help="replace an existing config file")
    sub.add_parser("presets", help="show model-specific prompt prefixes")
    sub.add_parser("doctor", help="inspect settings, the embedding endpoint and the index")
    s = sub.add_parser("search", help="search the index from the command line")
    s.add_argument("query"); s.add_argument("-k", type=_positive, help="cards to print (default: the memory's `results` setting, or 5)")
    s.add_argument("--mode", choices=("hybrid", "dense", "bm25"), default="hybrid")
    s.add_argument("--chars", type=_positive, default=300, help="characters of card text to print")
    a = ap.parse_args()
    if a.cmd == "demo":
        from .demo import run
        if a.memory != "main":
            ap.error("demo uses its own temporary memory")
        return run()

    try:
        from . import config
        if a.memory != "main":
            config.use_memory(a.memory)
    except ValueError as e:
        ap.error(str(e))
    if a.cmd == "import":
        return cmd_import(a)
    if a.cmd == "audit":
        from . import audit
        reg = Path(os.path.expanduser(a.registry)).read_text() if a.registry else ""
        r = audit.audit(Path(os.path.expanduser(a.vault)), a.stale_days, reg)
        print(audit.render(r, a.stale_days))
        sys.exit(1 if a.fail and audit.total_issues(r) else 0)
    if a.cmd == "observe":
        from . import observe
        res = a.result if a.result is not None else sys.stdin.read()
        print(observe.write(Path(os.path.expanduser(a.vault)), a.note, a.cmd_, res, a.summary))
        return
    try:
        if a.cmd in ("setup", "presets", "doctor"):
            from . import setup as settings_cli
            if a.cmd == "setup":
                return settings_cli.cmd_setup(a)
            if a.cmd == "presets":
                return settings_cli.cmd_presets()
            raise SystemExit(settings_cli.cmd_doctor())
        if a.cmd == "build":
            from . import store
            print(store.build(reembed=a.reembed))
            return
        from .search import Index
        if not config.DB.exists():
            raise RuntimeError("no index yet; run c2l " + ("" if a.memory == "main" else f"--memory {a.memory} ") + "build")
        ix = Index()
        hits = ix.search(a.query, a.k or config.RESULTS.get(a.memory, config.RESULTS_DEFAULT), mode=a.mode)
        if not hits:
            mem_flag = "" if a.memory == "main" else f"--memory {a.memory} "
            if not ix.status:
                print(f"c2l: index is empty; import a source and run c2l {mem_flag}build", file=sys.stderr)
            else:
                print("c2l: no matches; try a distinctive word from an imported card", file=sys.stderr)
        for cid in hits:
            c = ix.card(cid)
            print(f"[{c['id']}] {c['title']}  ({c['source']}, {c['date']})\n    {c['text'][:a.chars]}\n")
    except EOFError:
        ap.exit(1, "\nc2l: no answer on stdin; without a terminal use c2l setup --backend ... --yes\n")
    except (RuntimeError, ValueError, OSError) as e:
        ap.exit(1, f"c2l: {e}\n")


if __name__ == "__main__":
    main()
