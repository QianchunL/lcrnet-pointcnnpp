#!/usr/bin/env python3
"""Apply checked, idempotent model-entry patches; preserve mini baseline fixes."""
import ast
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LCR = ROOT / "LCR-Net"
EXPECTED = "b1d2263bdd7fcbbd96e59b9dbf4f74895675878d"


def main():
    head = subprocess.check_output(["git", "-C", str(LCR), "rev-parse", "HEAD"], text=True).strip()
    if head != EXPECTED:
        raise RuntimeError(f"Unsupported LCR-Net version: {head}")
    patches = json.loads((ROOT / "integration/model_entry_patches.json").read_text())
    changes = []
    imp = "from experiments.lcrnet.pointcnnpp import build_encoder\n"
    for p in patches:
        dest = LCR / p["path"]
        text = dest.read_text()
        if p["old"] in text:
            if text.count(p["old"]) != 1 or p["new"] in text:
                raise RuntimeError(f"Ambiguous constructor: {dest}")
            text = text.replace(p["old"], p["new"])
            text = imp + text
        elif text.count(p["new"]) != 1 or imp not in text:
            raise RuntimeError(f"Unknown model-entry contents: {dest}")
        ast.parse(text, filename=str(dest))
        changes.append((dest, text))
    source = ROOT / "integration/pointcnnpp"
    for path in source.glob("*.py"):
        ast.parse(path.read_text(), filename=str(path))
    # Validate everything before writing; no reset/checkout of existing mini fixes.
    target = LCR / "experiments/lcrnet/pointcnnpp"
    target.mkdir(exist_ok=True)
    for path in source.glob("*.py"):
        shutil.copy2(path, target / path.name)
    for dest, text in changes:
        dest.write_text(text)
    print("Installed shared encoder factory into four model entries; Vote_Encoder/KPDecoder preserved.")


if __name__ == "__main__":
    main()
