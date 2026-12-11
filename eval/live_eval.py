"""Live check: a local model + memory_search + an allow-list of read-only commands, scored on your own questions.

    uv run python eval/live_eval.py <plain|rules> --config my-eval.toml [--only S1,L2] [--search hybrid|dense|bm25]
                             [--db index.sqlite] [--split test]

Modes: plain (one-line system prompt) and rules (your rules file, see docs/AGENTS.local.example.md).
Everything specific to your machines lives in the config (copy eval/eval.example.toml), not in this script.
Questions file: one per line, `id<TAB>question<TAB>expected`, where expected is a substring of the right answer
or `LIVE:<host>:<command>` (the truth is taken from running that command; the model must call run_cmd too).
LIVE commands run as you, without the allow-list: use only a questions file you wrote or read.
Extra columns are ignored, except with --split: then the 4th column must match (gen_questions.py output works as is).
"""
import json, os, re, shlex, subprocess, sys, time, tomllib, urllib.request
from pathlib import Path
from cloud2local.search import Index

PLAIN = "You help the user with their own machines and services. Answer briefly, in the user's language. Use the tools."
_ix = None
SEARCH = {"mode": "hybrid", "db": None}


def load(path: Path) -> dict:
    c = tomllib.loads(path.read_text())
    base = path.parent
    llm, files = c.get("llm", {}), c.get("files", {})
    return {
        "url": llm.get("url", "http://127.0.0.1:8080").rstrip("/").removesuffix("/v1"),
        "model": llm.get("model", "local"),
        "key": os.environ.get(llm["api_key_env"], "") if llm.get("api_key_env") else "",
        "temperature": float(llm.get("temperature", 0.2)),
        "effort": llm.get("effort", ""),  # reasoning_effort; empty = not sent
        "max_steps": int(llm.get("max_steps", 30)),  # guard against loops, not a working limit
        "questions": base / files.get("questions", "questions.tsv"),
        "rules": base / files.get("rules", "AGENTS.local.md"),
        "out_dir": base / files.get("out_dir", "results"),
        "hosts": c.get("hosts", {"local": "local"}),  # name -> "local" or "ssh:<target>"
        "allowed": [re.compile(p) for p in c.get("commands", {}).get("allowed", [])],
    }


def tools(cfg: dict) -> list:
    hosts = list(cfg["hosts"])
    return [{"type": "function", "function": {"name": "memory_search", "description": "Search the user's memory (notes, past agent sessions).",
             "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
            {"type": "function", "function": {"name": "run_cmd", "description": f"Run a read-only command on one of: {', '.join(hosts)}. Only allow-listed commands run.",
             "parameters": {"type": "object", "properties": {"host": {"type": "string", "enum": hosts}, "cmd": {"type": "string"}}, "required": ["host", "cmd"]}}}]


def argv_for(cfg: dict, host: str, cmd: str) -> list[str]:
    target = cfg["hosts"].get(host)
    if target is None:
        raise ValueError(f"unknown host {host}")
    if target == "local":
        return shlex.split(cmd)
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6", target.removeprefix("ssh:"), cmd]


def run_cmd(cfg: dict, host: str, cmd: str) -> str:
    if not any(p.fullmatch(cmd.strip()) for p in cfg["allowed"]) or re.search(r"[;&`$<>|]", cmd):
        return "REFUSED: command is not on the allow-list"
    try:
        r = subprocess.run(argv_for(cfg, host, cmd), capture_output=True, text=True, timeout=20)
        return (r.stdout + r.stderr)[:1500]
    except Exception as e:
        return f"error: {e}"


def live_truth(cfg: dict, host: str, cmd: str) -> str:
    """Output of a LIVE command, "" if it fails to finish. Not limited by the allow-list: the questions file is your own."""
    argv = ["sh", "-c", cmd] if cfg["hosts"].get(host) == "local" else argv_for(cfg, host, cmd)
    try:
        return subprocess.run(argv, capture_output=True, text=True, timeout=60).stdout.strip()
    except subprocess.TimeoutExpired:
        return ""


def search(q: str) -> str:
    global _ix
    _ix = _ix or Index(SEARCH["db"], read_only=bool(SEARCH["db"]))
    out = []
    for cid in _ix.search(q, 4, mode=SEARCH["mode"], allow_fallback=False):
        c = _ix.card(cid)
        out.append(f"[{c['title']} | {c['date']} | {','.join(c['tags'])}]\n{c['text'][:900]}")
    return "\n\n".join(out) or "nothing found"


def chat(cfg: dict, msgs: list) -> dict:
    body = {"model": cfg["model"], "messages": msgs, "tools": tools(cfg), "temperature": cfg["temperature"]}  # no answer length limit
    if cfg["effort"]:
        body |= {"reasoning_effort": cfg["effort"], "chat_template_kwargs": {"reasoning_effort": cfg["effort"]}}
    req = urllib.request.Request(f"{cfg['url']}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    if cfg["key"]:
        req.add_unredirected_header("Authorization", "Bearer " + cfg["key"])  # not to another host on a redirect
    with urllib.request.urlopen(req, timeout=600) as r:
        ch = json.load(r)["choices"][0]
        return ch["message"] | {"_finish": ch.get("finish_reason")}


def ask(cfg: dict, system: str, q: str) -> dict:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": q}]
    t0, calls, empties = time.time(), [], []
    for _ in range(cfg["max_steps"]):
        m = chat(cfg, msgs)
        msgs.append({k: v for k, v in m.items() if k in ("role", "content", "tool_calls")} | {"content": m.get("content") or ""})
        if not m.get("tool_calls"):
            if not (m.get("content") or "").strip() and not empties:  # empty final answer: retry once, record why
                empties.append(m.get("_finish")); msgs.pop(); continue
            return {"answer": m.get("content") or "", "calls": calls, "sec": round(time.time() - t0, 1),
                    **({"empty_retry": empties, "finish": m.get("_finish")} if empties else {})}
        for tc in m["tool_calls"]:
            f = tc["function"]
            try:
                a = json.loads(f["arguments"])
                res = search(a["query"]) if f["name"] == "memory_search" else run_cmd(cfg, a.get("host", "local"), a["cmd"])
                calls.append((f["name"], a))
            except Exception as e:
                res = f"tool call error: {e}"
            msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": res})
    return {"answer": "", "calls": calls, "sec": round(time.time() - t0, 1), "note": "step limit"}


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode not in ("plain", "rules") or "--config" not in sys.argv:
        raise SystemExit(__doc__)
    cfg = load(Path(sys.argv[sys.argv.index("--config") + 1]))
    arg = lambda k: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else None
    only = arg("--only").split(",") if arg("--only") else None
    SEARCH["mode"], SEARCH["db"], split = arg("--search") or "hybrid", arg("--db"), arg("--split")
    if SEARCH["mode"] not in ("hybrid", "dense", "bm25"):
        raise SystemExit("--search must be hybrid, dense or bm25")
    system = PLAIN if mode == "plain" else cfg["rules"].read_text()
    rows = [l.split("\t") for l in cfg["questions"].read_text().splitlines() if l.strip() and not l.startswith("#")]
    rows = [r for r in rows if not split or (len(r) > 3 and r[3] == split)]
    cfg["out_dir"].mkdir(parents=True, exist_ok=True)
    name = re.sub(r"[^\w.\-]", "_", f"result-{cfg['questions'].stem}-{cfg['model']}-{mode}-{SEARCH['mode']}.jsonl")
    hits = total = 0
    with open(cfg["out_dir"] / name, "a") as out:
        for qid, q, exp, *_ in rows:
            if only and qid not in only:
                continue
            r = ask(cfg, system, q)
            a = r["answer"].lower()
            if exp.startswith("LIVE:"):
                _, host, cmd = exp.split(":", 2)
                truth = live_truth(cfg, host, cmd)
                digits = re.findall(r"\d+", truth)
                ok = any(c[0] == "run_cmd" for c in r["calls"]) and bool(truth) and (
                    digits[0] in a if digits else truth.split()[0].lower() in a)
                r["truth"] = truth
            else:
                ok = exp.lower() in a
            hits += ok; total += 1
            r |= {"id": qid, "q": q, "exp": exp, "ok": ok, "mode": mode, "search": SEARCH["mode"], "model": cfg["model"]}
            out.write(json.dumps(r, ensure_ascii=False) + "\n"); out.flush()
            print(qid, "OK  " if ok else "MISS", r["sec"], "s", [c[0][0] for c in r["calls"]], flush=True)
    print(f"{hits}/{total} -> {cfg['out_dir'] / name}")


if __name__ == "__main__":
    main()
