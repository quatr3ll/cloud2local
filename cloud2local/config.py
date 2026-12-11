"""TOML and environment settings. User data lives under C2L_HOME."""
import os
import re
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

from .notes_vocab import VOCAB
from .presets import PRESETS

DEFAULT_MODEL = "~/models/embeddinggemma/embeddinggemma-300M-Q8_0.gguf"
RESULTS_DEFAULT, RESULTS_MAX = 5, 30   # cards per search: the default, and the most a [memory.<name>] may ask for
BACKENDS = ("llama", "openai", "none")


def config_path() -> Path:
    return Path(os.environ.get("C2L_CONFIG", "~/.config/cloud2local/config.toml")).expanduser()


def read_config(path: Path) -> dict:
    try:
        with path.open("rb") as f:
            return tomllib.load(f)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        raise ValueError(f"{path}: {e}") from e


def resolve(data: dict, env=None) -> tuple[dict, dict]:
    env = os.environ if env is None else env
    values, sources = {}, {}

    def get(name, section, key, var, default):
        table = data if section is None else data.get(section, {})
        label = f"{section}.{key}" if section else key
        if not isinstance(table, dict):
            raise ValueError(f"[{section}] must be a TOML table")
        if var and var in env:
            value, source = env[var], f"env ({var})"
            if isinstance(default, int):
                try:
                    value = int(value)
                except ValueError:
                    raise ValueError(f"{var} must be an integer") from None
        elif key in table:
            value, source = table[key], "config"
        else:
            value, source = default, "default"
        if type(value) is not type(default):
            raise ValueError(f"{label} must be a {type(default).__name__}")
        values[name], sources[name] = value, source
        return value

    get("home", None, "home", "C2L_HOME", "~/.local/share/cloud2local")
    url = get("url", "embed", "url", "C2L_EMBED_URL", "")
    emb = data.get("embed") if isinstance(data.get("embed"), dict) else {}
    has_model = bool(emb.get("model") or env.get("C2L_MODEL"))
    backend = get("backend", "embed", "backend", None, "openai" if url else "llama" if has_model else "none")
    if (url or has_model) and sources["backend"] == "default":
        sources["backend"] = sources["url"] + " (inferred from URL)" if url else "inferred from the model setting"
    if backend not in BACKENDS:
        raise ValueError(f"embed.backend must be one of {', '.join(BACKENDS)}")
    legacy_remote = backend == "openai" and bool(env.get("C2L_EMBED_URL")) and "backend" not in data.get("embed", {})
    preset = get("preset", "embed", "preset", None, "embeddinggemma" if backend == "llama" or legacy_remote else "none")
    if preset not in PRESETS:
        raise ValueError(f"unknown embed.preset {preset!r}; run c2l presets")
    get("model", "embed", "model", "C2L_MODEL", DEFAULT_MODEL if backend == "llama" else "")
    values["legacy_remote"] = legacy_remote and not values["model"]
    get("model_id", "embed", "id", "C2L_EMBED_ID", "")
    get("api_key_env", "embed", "api_key_env", None, "")
    doc, query, _ = PRESETS[preset]
    get("doc_prefix", "embed", "doc_prefix", "C2L_DOC_PREFIX", doc)
    get("query_prefix", "embed", "query_prefix", "C2L_QUERY_PREFIX", query)
    for name in ("doc_prefix", "query_prefix"):
        if sources[name] == "default" and sources["preset"] == "config":
            sources[name] = f"config (preset {preset})"
    try:
        values["doc_prefix"].format(title="title")
    except (ValueError, KeyError, IndexError, AttributeError) as e:
        raise ValueError("embed.doc_prefix can use {title}; escape literal braces as {{ and }}") from e
    get("port", "embed", "port", "C2L_EMBED_PORT", 8791)
    get("batch", "embed", "batch", None, 16)
    get("ctx", "embed", "ctx", None, 2048)
    get("gpu_layers", "embed", "gpu_layers", None, 0)
    get("llama_server", "embed", "llama_server", "LLAMA_SERVER", "llama-server")
    get("chunk_tokens", "index", "chunk_tokens", "C2L_CHUNK_TOKENS", 350)
    lang = get("notes_lang", "notes", "lang", "C2L_NOTES_LANG", "en")
    if lang not in VOCAB:
        raise ValueError(f"notes.lang must be one of {', '.join(VOCAB)}")
    get("distill_url", "distill", "url", "C2L_LLM_URL", "")
    get("distill_model", "distill", "model", "C2L_LLM_MODEL", "")
    get("distill_api_key_env", "distill", "api_key_env", None, "")
    get("distill_window", "distill", "window", "C2L_DISTILL_WINDOW", 2500)
    sources["distill_key"] = "env (C2L_LLM_KEY)" if "C2L_LLM_KEY" in env else sources["distill_api_key_env"]
    if not 1 <= values["port"] <= 65535:
        raise ValueError("embed.port must be between 1 and 65535")
    for name in ("batch", "ctx", "chunk_tokens", "distill_window"):
        if values[name] < 1:
            raise ValueError(f"{name} must be positive")
    return values, sources


def read_memories(data: dict) -> dict[str, str]:
    """[memory.<name>] tables -> {name: description for the model}. "main" always exists; each other name is a separate
    index with its own search tool, and the description is how the model chooses between the tools."""
    tables = data.get("memory", {})
    if not isinstance(tables, dict) or not all(isinstance(t, dict) for t in tables.values()):
        raise ValueError('memories must be TOML tables: [memory.<name>] with a description')
    out = {"main": ""}
    for name, table in tables.items():
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,30}", name) or name == "memory":
            raise ValueError(f"memory name {name!r}: use lowercase letters, digits and _ (not \"memory\")")
        if unknown := set(table) - {"description", "results"}:
            raise ValueError(f"[memory.{name}]: unknown keys {sorted(unknown)}")
        n = table.get("results", RESULTS_DEFAULT)
        if type(n) is not int or not 1 <= n <= RESULTS_MAX:
            raise ValueError(f"[memory.{name}]: results must be an integer from 1 to {RESULTS_MAX}")
        description = table.get("description", "")
        if not isinstance(description, str) or (name != "main" and not description.strip()):
            raise ValueError(f"[memory.{name}] needs a description: the model picks the tool by it")
        out[name] = description.strip()
    return out


def read_results(data: dict) -> dict[str, int]:
    """How many cards a search returns unless the caller says otherwise (checked by read_memories)."""
    return {name: table.get("results", RESULTS_DEFAULT) for name, table in data.get("memory", {}).items()}


def memory_home(name: str) -> Path:
    if name not in MEMORIES:
        raise ValueError(f"unknown memory {name!r}; defined: {', '.join(MEMORIES)} (add [memory.{name}] to {CONFIG_PATH})")
    return HOME if name == "main" else HOME / "memories" / name


def use_memory(name: str) -> None:
    """Point import, build and search at one of the memories."""
    global CARDS_DIR, DB
    home = memory_home(name)
    CARDS_DIR, DB = home / "cards", home / "index.sqlite"


def public_url(url: str) -> str:
    """Hide credentials, query and fragment in diagnostics."""
    parts = urlsplit(url)
    return parts._replace(netloc=parts.netloc.rsplit("@", 1)[-1], query="", fragment="").geturl()


CONFIG_PATH = config_path()
_DATA = read_config(CONFIG_PATH)
SETTINGS, SOURCES = resolve(_DATA)
MEMORIES = read_memories(_DATA)
RESULTS = read_results(_DATA)
HOME = Path(SETTINGS["home"]).expanduser()
CARDS_DIR = HOME / "cards"
DB = HOME / "index.sqlite"
DOC_PREFIX = SETTINGS["doc_prefix"]
QUERY_PREFIX = SETTINGS["query_prefix"]
CHUNK_TOKENS = SETTINGS["chunk_tokens"]
