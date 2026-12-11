"""Interactive setup and configuration diagnostics for the CLI."""
import json, os, sqlite3, sys, tempfile
from contextlib import closing
from pathlib import Path

from . import config, embed
from .presets import PRESETS
from .search import Index, VectorSearchError

_KEYS = {
    "embed": ("backend", "preset", "model", "url", "api_key_env", "doc_prefix", "query_prefix",
              "batch", "ctx", "gpu_layers", "port", "id", "llama_server"),
    "index": ("chunk_tokens",),
    "notes": ("lang",),
    "distill": ("url", "model", "api_key_env", "window"),
}


def _prompt(label, default=""):
    return input(f"{label} [{default}]: ").strip() or default


def _prefix(label, default):
    value = input(f"{label} ({default!r}; Enter keeps it, /empty clears it): ")
    if value == "/empty":
        return ""
    return value.replace(r"\n", "\n") if value else default


def _serialize(data: dict) -> str:
    lines = []
    if "home" in data:
        lines.append("home = " + json.dumps(data["home"], ensure_ascii=False))
        lines.append("")
    for section, keys in _KEYS.items():
        table = data.get(section, {})
        if table:
            lines.append(f"[{section}]")
            lines.extend(f"{k} = {json.dumps(table[k], ensure_ascii=False)}" for k in keys if k in table)
            lines.append("")
    for name, table in data.get("memory", {}).items():
        lines.append(f"[memory.{name}]")
        lines.extend(f"{k} = {json.dumps(v, ensure_ascii=False)}" for k, v in table.items())
        lines.append("")
    return "\n".join(lines)


def _write(path: Path, data: dict, overwrite: bool):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(_serialize(data))
            f.close()
            if overwrite:
                os.replace(tmp, path)
            else:
                os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def _choices(a, table, interactive):
    current = config.SETTINGS
    backend = a.backend or table.get("backend") or current["backend"]
    if interactive and a.backend is None:
        backend = _prompt("Backend (llama/openai/none)", backend)
    if backend not in config.BACKENDS:
        raise ValueError(f"unknown embedding backend: {backend!r}")
    table["backend"] = backend
    if backend == "none":
        return

    preset = a.preset or table.get("preset") or ("embeddinggemma" if backend == "llama" else "none")
    if interactive and a.preset is None:
        print("Presets: " + ", ".join(PRESETS))
        preset = _prompt("Preset", preset)
    if preset not in PRESETS:
        raise ValueError(f"unknown preset: {preset!r}")
    table["preset"] = preset
    doc, query, _ = PRESETS[preset]

    model = a.model if a.model is not None else table.get("model")
    if model is None:
        model = current["model"] if backend == current["backend"] else ""
        if backend == "llama":
            model = model or config.DEFAULT_MODEL
    if interactive and a.model is None:
        model = _prompt("GGUF path" if backend == "llama" else "Endpoint model ID", model)
    if model:
        table["model"] = model

    if backend == "openai":
        for key, label in (("url", "Embedding URL"), ("api_key_env", "API key environment variable (optional)")):
            value = getattr(a, key)
            if value is None:
                value = table.get(key, current[key])
                if interactive:
                    value = _prompt(label, value)
            if value:
                table[key] = value
            else:
                table.pop(key, None)

    for name, default in (("doc_prefix", doc), ("query_prefix", query)):
        value = getattr(a, name)
        if value is None and interactive:
            value = _prefix(name, table.get(name, default))
            if name not in table and value == default:
                continue
        if value is not None:
            table[name] = value


def cmd_setup(a):
    path = config.CONFIG_PATH
    interactive = not a.yes and (sys.stdin.isatty() or a.backend is None)
    overwrite = a.force
    if (path.exists() or path.is_symlink()) and not overwrite:
        print(f"Config file already exists at {path}")
        overwrite = interactive and input("Overwrite? [y/N]: ").strip().lower() in ("y", "yes")
        if not overwrite:
            raise RuntimeError("config file kept; use --force to replace it")
    data = config.read_config(path)
    _choices(a, data.setdefault("embed", {}), interactive)
    values, sources = config.resolve(data)
    for name in ("model", "url", "doc_prefix", "query_prefix"):
        if values["backend"] != "none" and sources[name].startswith("env"):
            print(f"{name} uses {sources[name]} when testing and running")
    client = embed.Client(values)
    if client.backend == "llama":
        client.local_files()
    if client.backend == "none":
        print("Embeddings disabled. Search will use BM25.")
    else:
        dim, seconds = embed.probe(client)
        print(f"Embedding OK, {dim} dimensions in {seconds * 1000:.0f} ms")
    try:
        _write(path, data, overwrite)
    except FileExistsError:
        raise RuntimeError(f"config file already exists at {path}; use --force to replace it") from None
    print(f"Config written to {path}")


def cmd_presets():
    for name, (doc, query, note) in PRESETS.items():
        print(f"{name}\n  doc={doc!r}\n  query={query!r}\n  {note}")


def _doctor_index(endpoint):
    try:
        index = Index(read_only=True)
    except sqlite3.Error as e:
        print(f"Index unavailable: {e}")
        print("Vector search: off: index unavailable")
        return
    with closing(index.con) as con:
        cards = con.execute("SELECT count(*) FROM cards").fetchone()[0]
        vectors = con.execute("SELECT count(*) FROM vecs").fetchone()[0]
        meta = index.meta
        try:
            dim = index.dimension
        except VectorSearchError:
            dim = "inconsistent"
        print(f"Index: {cards} cards, {vectors} vectors, dimension {dim}, built {meta.get('built_at', 'unknown')}")
        print(f"Index embedding: {meta.get('backend', 'unknown')} / {meta.get('model_id') or 'unknown'}")
        print(f"Index signature: {meta.get('signature') or 'unknown (legacy index)'}")
        print(f"Vector search: {index.vector_status(endpoint)}")
        if not index.disabled_reason and "query_prefix" in meta and meta["query_prefix"] != config.QUERY_PREFIX:
            print(f"Warning: query prefix differs from the index (built with {meta['query_prefix']!r})")


def cmd_doctor():
    print(f"Config: {config.CONFIG_PATH} ({'present' if config.CONFIG_PATH.is_file() else 'missing'})")
    for name, value in config.SETTINGS.items():
        if name == "legacy_remote":
            continue
        if name.endswith("url"):
            value = config.public_url(value)
        print(f"{name} = {value!r} [{config.SOURCES[name]}]")
    embed_key_env = config.SETTINGS["api_key_env"]
    if config.SETTINGS["backend"] == "openai" and embed_key_env:
        print(f"Embedding API key present: {'yes' if os.environ.get(embed_key_env) else 'no'} [env ({embed_key_env})]")
    key_name = config.SETTINGS["distill_api_key_env"]
    key = os.environ.get("C2L_LLM_KEY", os.environ.get(key_name) if key_name else None)
    print(f"Distill API key present: {'yes' if key else 'no'} [{config.SOURCES['distill_key']}]")
    print(f"MCP token present: {'yes' if os.environ.get('C2L_MCP_TOKEN') else 'no'} [env (C2L_MCP_TOKEN)]")
    hosts_source = "env (C2L_ALLOWED_HOSTS)" if "C2L_ALLOWED_HOSTS" in os.environ else "default"
    print(f"MCP extra allowed hosts: {os.environ.get('C2L_ALLOWED_HOSTS', '')!r} [{hosts_source}]")
    client = embed._client
    print(f"Index path: {config.DB}")
    for name in config.MEMORIES:
        if name != "main":
            db = config.memory_home(name) / "index.sqlite"
            print(f"Memory {name}: tool {name}_search, index {db} ({'present' if db.exists() else 'not built'})")
    endpoint = (None, 0, None)
    if client.backend == "none":
        print("Embedding endpoint check skipped (backend none)")
    else:
        endpoint = embed.check_endpoint()
        dimension, seconds, error = endpoint
        if error is None:
            print(f"Embedding endpoint: {client.base}/embeddings ({dimension} dimensions in {seconds * 1000:.0f} ms)")
        else:
            print(f"Embedding endpoint failed: {error}")
    signature = None
    if endpoint[2] is None or not client.legacy_remote:
        try:
            meta = embed.index_metadata()
            signature = meta["signature"]
            if meta["model_id"]:
                print(f"Effective embedding model ID: {meta['model_id']!r}")
        except (RuntimeError, ValueError, OSError) as e:
            print(f"Embedding identity unavailable: {e}")
    print(f"Configured signature: {signature or 'unavailable'}")
    _doctor_index(endpoint)
    return 0 if endpoint[2] is None else 1
