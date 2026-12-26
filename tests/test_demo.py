import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class Demo(unittest.TestCase):
    def test_demo_ignores_existing_settings_and_cleans_up(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "config.toml"
            config.write_text("invalid [", encoding="utf-8")
            env = dict(os.environ, C2L_CONFIG=str(config), C2L_HOME=tmp, TMPDIR=tmp,
                       C2L_CHUNK_TOKENS="invalid", C2L_EMBED_URL="http://127.0.0.1:1")
            result = subprocess.run([sys.executable, "-m", "cloud2local.cli", "demo"],
                                    env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("'cards': 1", result.stdout)
            self.assertIn("'vectors': 0", result.stdout)
            self.assertIn("4317 because the test runner already uses 3000", result.stdout)
            self.assertEqual(list(root.iterdir()), [config])
            self.assertEqual(config.read_text(), "invalid [")
