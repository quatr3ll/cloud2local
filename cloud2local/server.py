"""MCP server: search over the local memory. Exposed to a local model as tools, not auto-injected into the prompt."""
import hmac, os
from mcp.server.fastmcp import FastMCP
from . import config
from .search import Index

def _security():
    """Allow loopback and the comma-separated LAN hosts configured in C2L_ALLOWED_HOSTS."""
    from mcp.server.transport_security import TransportSecuritySettings
    extra = [h.strip() for h in os.environ.get("C2L_ALLOWED_HOSTS", "").split(",") if h.strip()]
    return TransportSecuritySettings(enable_dns_rebinding_protection=True,
                                     allowed_hosts=["127.0.0.1:*", "localhost:*", "[::1]:*"] + extra,
                                     allowed_origins=["http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*"])


mcp = FastMCP("cloud2local", transport_security=_security(), instructions=(
    "The user's long-term memory, exported from cloud agent sessions and notes. Call memory_search first; "
    "respect each card's date and status: a fact may be outdated, verify on the machine when in doubt."
    + "".join(f"\n{name}_search: {d}" for name, d in config.MEMORIES.items() if name != "main")))
_open: dict[str, tuple[Index, float]] = {}


def ix(name: str = "main") -> Index:
    """Reopen the index after a rebuild so MCP can serve the new data without restarting."""
    db = config.memory_home(name) / "index.sqlite"
    if not db.exists():
        command = "c2l build" if name == "main" else f"c2l --memory {name} build"
        raise RuntimeError(f"this memory has no index yet; run {command}")
    m = db.stat().st_mtime
    if name not in _open or m != _open[name][1]:
        _open[name] = Index(db), m
    return _open[name][0]


def _brief(c: dict) -> str:
    """A search hit as plain text: JSON wrapping is prompt a local model reads for nothing."""
    notes = ", ".join(x for x in (c["date"], c["status"] if c["status"] != "unknown" else "") if x)
    return f"# {c['title']}{f' ({notes})' if notes else ''}\n{c['text']}\n[id: {c['id']}]"


_FIELDS = ("id", "title", "text", "source", "date", "status", "tags", "evidence", "keywords", "questions")
_RETURNS = "Returns up to k cards as text: title (date, status if known), text, id for memory_get."


def _default_k(name: str) -> int:
    return config.RESULTS.get(name, config.RESULTS_DEFAULT)


def _search(name: str, query: str, k: int) -> list[str]:
    i = ix(name)
    return [_brief(i.card(cid)) for cid in i.search(query, max(1, min(k, max(15, _default_k(name)))))]


_MAIN = config.MEMORIES["main"] or ("Search the user's past agent sessions (and notes, if imported): decisions, commands, paths, "
                                    "how something was done. Any language.")


@mcp.tool(description=f"{_MAIN} {_RETURNS}", structured_output=False)
def memory_search(query: str, k: int = _default_k("main")) -> list[str]:
    return _search("main", query, k)


def _add_search_tool(name: str, description: str) -> None:
    def search(query: str, k: int = _default_k(name)) -> list[str]:
        return _search(name, query, k)
    mcp.tool(name=f"{name}_search", description=f"{description} {_RETURNS}", structured_output=False)(search)


for _name, _description in config.MEMORIES.items():
    if _name != "main":
        _add_search_tool(_name, _description)


@mcp.tool()
def memory_get(card_id: str) -> dict:
    """Full card by id, including its source, tags, the verbatim evidence quote, keywords and typical questions."""
    for name in config.MEMORIES:
        try:
            c = ix(name).card(card_id)
        except RuntimeError:  # not built yet
            continue
        if c:
            return {f: c[f] for f in _FIELDS}
    return {"error": f"no card {card_id}"}


@mcp.tool()
def memory_stats() -> dict:
    """Index size, sources and status distribution of every memory."""
    stats = {}
    for name in config.MEMORIES:
        try:
            stats[name] = _stats(ix(name))
        except RuntimeError as e:
            stats[name] = {"error": str(e)}
    return stats.pop("main") | ({"memories": stats} if stats else {})


def _stats(i: Index) -> dict:
    con = i.con
    return {"vector_search": i.vector_status(),
            "cards": con.execute("SELECT count(*) FROM cards").fetchone()[0],
            "sources": [r[0] for r in con.execute("SELECT DISTINCT source FROM cards ORDER BY 1 LIMIT 200")],
            "status": {r[0]: r[1] for r in con.execute("SELECT status, count(*) FROM cards GROUP BY 1")}}


class BearerAuth:
    """ASGI authentication that preserves streaming and allows public health checks."""
    def __init__(self, app, token: str):
        self.app, self.token = app, token.encode()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"] != "/health":
            h = dict(scope["headers"]).get(b"authorization", b"")
            if not hmac.compare_digest(h, b"Bearer " + self.token):
                await send({"type": "http.response.start", "status": 401, "headers": [(b"content-type", b"text/plain")]})
                await send({"type": "http.response.body", "body": b"unauthorized"})
                return
        await self.app(scope, receive, send)


def http_app(token: str | None):
    from starlette.responses import PlainTextResponse
    from starlette.routing import Route
    app = mcp.streamable_http_app()
    app.router.routes.insert(0, Route("/health", lambda r: PlainTextResponse("ok")))
    return BearerAuth(app, token) if token else app


def main():
    import argparse
    ap = argparse.ArgumentParser(description="MCP search server (stdio by default)")
    ap.add_argument("--http", action="store_true", help="serve streamable HTTP at /mcp instead of stdio")
    ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=8894)
    a = ap.parse_args()
    if not a.http:
        mcp.run()
        return
    token = os.environ.get("C2L_MCP_TOKEN")
    if not token and a.host not in ("127.0.0.1", "::1", "localhost"):
        raise SystemExit("refusing to listen on a non-loopback address without C2L_MCP_TOKEN")
    import uvicorn
    uvicorn.run(http_app(token), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
