"""Embedding client for local GGUFs and OpenAI-compatible servers."""
import http.client, json, os, shutil, subprocess, time, urllib.error, urllib.request
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from . import config
from .redact import redact

LOG = os.path.expanduser("~/.cache/cloud2local-llama.log")


class Client:
    def __init__(self, settings):
        self.settings = settings
        self.backend = settings["backend"]
        self.model = settings["model"]
        self._discovered_model = ""
        self.legacy_remote = settings["legacy_remote"]
        self.url = (settings["url"] if self.backend == "openai"
                    else f"http://127.0.0.1:{settings['port']}").rstrip("/")
        self.base = self.url if self.url.endswith("/v1") else self.url + "/v1"
        if self.backend == "llama":
            self.model = os.path.abspath(os.path.expanduser(self.model))

    def _api_key(self) -> str:
        name = self.settings["api_key_env"] if self.backend == "openai" else ""
        if not name:
            return ""
        key = os.environ.get(name)
        if not key:
            raise RuntimeError(f"embedding API key environment variable {name} is unset or empty")
        return key

    def _http_request(self, path, key, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data, {"Content-Type": "application/json"})
        if key:
            req.add_unredirected_header("Authorization", "Bearer " + key)
        return req

    def _check_url(self):
        parts = urlsplit(self.url)
        if parts.scheme not in ("http", "https") or not parts.hostname or parts.username is not None or parts.query or parts.fragment:
            raise RuntimeError("set embed.url to an http(s) base URL without credentials, query or fragment")

    def _model_from_server(self) -> str:
        req = self._http_request("/models", self._api_key())
        try:
            with urllib.request.urlopen(req, timeout=2) as r:
                model = json.load(r)["data"][0]["id"]
                return model if isinstance(model, str) else ""
        except urllib.error.HTTPError as e:
            e.close()
            if self.legacy_remote and e.code >= 500:
                raise RuntimeError(f"embedding model discovery at {req.full_url} failed: HTTP {e.code}") from None
        except (OSError, http.client.HTTPException) as e:
            if self.legacy_remote:
                raise RuntimeError(f"embedding model discovery at {req.full_url} failed: {e}") from None
        except (ValueError, TypeError, KeyError, IndexError):
            pass
        return ""

    @property
    def request_model(self) -> str:
        if self.legacy_remote:
            self._check_url()
            if not self._discovered_model:
                self._discovered_model = self._model_from_server()
            return self._discovered_model or os.path.basename(config.DEFAULT_MODEL)
        if self.backend == "openai" and not self.model:
            raise RuntimeError("set embed.model or C2L_MODEL to the endpoint model id")
        return self.model

    @property
    def model_id(self) -> str:
        return self.settings["model_id"] or self.request_model

    def local_files(self) -> str:
        exe = shutil.which(os.path.expanduser(self.settings["llama_server"] or "llama-server"))
        if not exe or not Path(self.model).is_file():
            raise RuntimeError(f"need llama-server (on PATH or set LLAMA_SERVER) and an existing GGUF: {self.model}")
        return exe

    def _alive(self) -> bool:
        try:
            with urllib.request.urlopen(self.url + "/health", timeout=1) as r:
                return r.status == 200
        except OSError:
            return False

    def _check_local_model(self):
        model = self._model_from_server()
        if not model or os.path.realpath(model) == os.path.realpath(self.model):
            return
        if os.path.basename(model) == model and model == os.path.basename(self.model):
            return
        raise RuntimeError(f"llama-server on {self.url} serves {model!r}, expected {self.model!r}; "
                           "stop that server or choose another embed.port")

    def ensure_local(self) -> None:
        if self._alive():
            self._check_local_model()
            return
        exe = self.local_files()
        os.makedirs(os.path.dirname(LOG), exist_ok=True)
        ctx = str(self.settings["ctx"])
        with open(LOG, "ab") as log:
            proc = subprocess.Popen(
                [exe, "-m", self.model, "--embeddings", "--host", "127.0.0.1", "--port", str(self.settings["port"]),
                 "-c", ctx, "-b", ctx, "-ub", ctx, "-ngl", str(self.settings["gpu_layers"]), "--no-webui"],
                stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True)
        for _ in range(120):
            if self._alive():
                self._check_local_model()
                return
            if proc.poll() is not None:
                break
            time.sleep(0.5)
        raise RuntimeError(f"llama-server did not start on {self.url}; see {LOG}")

    def _request(self, texts: list[str], timeout: float) -> np.ndarray:
        endpoint = self.base + "/embeddings"
        body = {"input": texts}
        if self.backend == "openai":
            body["model"] = self.request_model
        key = self._api_key()
        req = self._http_request("/embeddings", key, body)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                rows = sorted(json.load(r)["data"], key=lambda d: d["index"])
            if [d["index"] for d in rows] != list(range(len(texts))):
                raise ValueError("unexpected embedding indexes")
            vectors = np.asarray([d["embedding"] for d in rows], dtype=np.float32)
            if vectors.ndim != 2 or not vectors.shape[1] or not np.isfinite(vectors).all():
                raise ValueError("expected finite vectors with a consistent dimension")
        except urllib.error.HTTPError as e:
            with e:
                excerpt = e.read(1024).decode(errors="replace")
            if key:
                excerpt = excerpt.replace(key, "[REDACTED]")
            excerpt = redact(excerpt)[0]  # a server may quote the text it was sent
            raise RuntimeError(f"embedding request to {endpoint} failed: HTTP {e.code}: {excerpt[:300]!r}") from None
        except (OSError, http.client.HTTPException) as e:
            raise RuntimeError(f"embedding request to {endpoint} failed: {e}") from None
        except (ValueError, KeyError, TypeError) as e:
            raise RuntimeError(f"invalid embedding response from {endpoint}: {type(e).__name__}") from None
        norm = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norm == 0, 1, norm)

    def embed(self, texts: list[str], timeout: float = 120) -> np.ndarray:
        if self.backend == "none" or not texts:
            return np.empty((0, 0), dtype=np.float32)
        self._check_url()
        if self.backend == "llama":
            self.ensure_local()
        batch = self.settings["batch"]
        batches = [self._request(texts[i:i + batch], timeout) for i in range(0, len(texts), batch)]
        if any(v.shape[1] != batches[0].shape[1] for v in batches):
            raise RuntimeError(f"embedding dimension changed between batches at {self.base}/embeddings")
        return np.concatenate(batches)


_client = Client(config.SETTINGS)
_sig: str | None = None


def signature() -> str:
    """Identity of the document vectors, portable across embedding backends."""
    if _sig is not None:
        return _sig
    if _client.backend == "none":
        return "none"
    return os.path.basename(_client.model_id) + "|" + config.DOC_PREFIX


def index_metadata() -> dict:
    return {"backend": _client.backend, "model_id": "" if _client.backend == "none" else _client.model_id,
            "signature": signature(), "query_prefix": config.QUERY_PREFIX}


def probe(client: Client) -> tuple[int, float]:
    start = time.monotonic()
    v = client.embed(["connection test"], timeout=10)
    return v.shape[1], time.monotonic() - start


def _embed(texts: list[str], *, timeout: float = 120) -> np.ndarray:
    return _client.embed(texts, timeout=timeout)


def embed_docs(pairs: list[tuple[str, str]]) -> np.ndarray:
    return _embed([config.DOC_PREFIX.format(title=t or "none") + x for t, x in pairs])


def embed_queries(qs: list[str]) -> np.ndarray:
    return _embed([config.QUERY_PREFIX + q for q in qs], timeout=10)



def check_endpoint() -> tuple[int | None, float, str | None]:
    try:
        dimension, seconds = probe(_client)
        return dimension, seconds, None
    except (RuntimeError, OSError, ValueError) as e:
        return None, 0, str(e)
