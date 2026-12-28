#!/usr/bin/env python3
"""Apply verified upstream LCR-Net demo fixes to the submodule checkout."""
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

for relative in (
    "experiments/lcrnet/modules/thdroformer/Rotary3DPosEmb.py",
    "experiments/lcrnet/modules/thdroformer/rpetransformer.py",
):
    module = Path(__file__).resolve().parents[1] / "LCR-Net" / relative
    source = module.read_text(encoding="utf-8")
    old_expr = "np.int(feature_dim/2)"
    new_expr = "feature_dim // 2"
    if old_expr not in source:
        if new_expr in source:
            print(f"Already fixed: {module}")
            continue
        raise SystemExit(f"Expected NumPy alias not found: {module}")
    if source.count(old_expr) != 1:
        raise SystemExit(f"Expected exactly one NumPy alias: {module}")
    patched = source.replace(old_expr, new_expr, 1)
    ast.parse(patched, filename=str(module))
    module.write_text(patched, encoding="utf-8")
    print(f"Fixed: {module}")
