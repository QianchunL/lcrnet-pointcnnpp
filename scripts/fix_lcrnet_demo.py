#!/usr/bin/env python3
"""Apply the upstream LCR-Net demo dataset_root fix to the submodule checkout."""
from pathlib import Path
import ast

target = (
    Path(__file__).resolve().parents[1]
    / "LCR-Net/experiments/lcrnet/datasets/loop_closure/kitti/dataset_demo.py"
)
old = (
    "            anc_frame = self.anc_frame[index]\n"
    "            data_dict['transform'] = None\n"
)
new = (
    "            anc_frame = self.anc_frame[index]\n"
    "            dataset_root = self.dataset_root\n"
    "            data_dict['transform'] = None\n"
)
source = target.read_text(encoding="utf-8")
if new in source:
    print(f"Already fixed: {target}")
elif source.count(old) != 1:
    raise SystemExit(f"Expected demo code not found exactly once: {target}")
else:
    patched = source.replace(old, new, 1)
    ast.parse(patched, filename=str(target))
    target.write_text(patched, encoding="utf-8")
    print(f"Fixed: {target}")
