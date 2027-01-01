"""CPU-only installer checks; GPU behavior is tested by the smoke scripts."""
import ast
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("installer", ROOT / "scripts/install_pointcnnpp_adapter.py")
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)


class InstallerTest(unittest.TestCase):
    def test_idempotent_preserves_other_edits(self):
        patches = json.loads((ROOT / "integration/model_entry_patches.json").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lcr = root / "LCR-Net"
            for p in patches:
                dest = lcr / p["path"]
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text("# existing mini fix\nclass Model:\n    def __init__(self, cfg):\n        " + p["old"] + "\n")
            with patch.object(installer, "ROOT", ROOT), patch.object(installer, "LCR", lcr), patch.object(installer.subprocess, "check_output", return_value=installer.EXPECTED):
                installer.main()
                once = {p["path"]: (lcr / p["path"]).read_text() for p in patches}
                installer.main()
                for p in patches:
                    text = (lcr / p["path"]).read_text()
                    self.assertEqual(text, once[p["path"]])
                    self.assertIn("# existing mini fix", text)
                    self.assertIn(p["new"], text)
                    ast.parse(text)

    def test_all_python_parses(self):
        for folder in ("integration", "scripts", "tests"):
            for path in (ROOT / folder).rglob("*.py"):
                ast.parse(path.read_text(), filename=str(path))


if __name__ == "__main__":
    unittest.main()
