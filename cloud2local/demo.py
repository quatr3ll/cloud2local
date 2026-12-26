"""Run the real CLI pipeline without loading user settings."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

SESSION = """\
{"type":"user","timestamp":"2026-12-01","message":{"content":"Why did we move the preview server?"}}
{"type":"assistant","message":{"content":"We moved preview to port 4317 because the test runner already uses 3000."}}
"""


def run() -> None:
    with tempfile.TemporaryDirectory(prefix="c2l-demo-") as tmp:
        home = Path(tmp)
        sample = home / "sample"
        sample.mkdir()
        (sample / "preview.jsonl").write_text(SESSION, encoding="utf-8")
        # Config is loaded at import time. Give each stage a clean process.
        env = {k: v for k, v in os.environ.items() if not k.startswith("C2L_")}
        env.update(C2L_HOME=tmp, C2L_CONFIG=str(home / "config.toml"))
        print("Offline demo: fictional session, temporary index.", flush=True)
        steps = [
            ("import", "claude", str(sample)),
            ("build",),
            ("search", "preview port", "-k", "1"),
        ]
        for args in steps:
            result = subprocess.run(
                [sys.executable, "-m", "cloud2local.cli", *args],
                env=env, stdout=subprocess.PIPE, text=True,
            )
            if result.returncode:
                sys.exit(result.returncode)
            # Skip the normal import hint to build an index manually.
            if args[0] == "build":
                print(result.stdout.strip())
            elif args[0] == "search":
                print('$ c2l search "preview port" -k 1')
                print(result.stdout.rstrip())
