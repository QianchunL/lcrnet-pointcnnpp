#!/usr/bin/env python3
"""Set LCR-Net's local KITTI and output paths for stage-one mini experiments."""
import argparse
import ast
from pathlib import Path

project = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--data-root", type=Path, default=Path("/workspace/mini_dataset"))
parser.add_argument("--output-root", type=Path, default=Path("/workspace/lcrnet-output/stage1-baseline"))
args = parser.parse_args()
data_root = args.data_root.resolve()
output_root = args.output_root.resolve()

for seq in ("02", "05"):
    for required in (
        data_root / "sequences" / seq / "velodyne" / "000000.bin",
        data_root / "sequences" / seq / "calib.txt",
        data_root / "poses" / f"{seq}.txt",
    ):
        if not required.is_file():
            parser.error(f"Missing required KITTI file: {required}")

model_path = project / "LCR-Net/experiments/lcrnet/config_model.py"
reg_path = project / "LCR-Net/experiments/lcrnet/config_reg.py"
changes = (
    (model_path, "_C.data.dataset_root = '/mnt/Mount/Dataset/KITTI_odometry'", f"_C.data.dataset_root = {str(data_root)!r}"),
    (model_path, "_C.output_root = osp.join('/mnt/Mount/LCRNet-output')", f"_C.output_root = {str(output_root)!r}"),
    (reg_path, "_C.output_dir = osp.join('/mnt/Mount/LCRNet-output','registration')", f"_C.output_dir = osp.join({str(output_root)!r}, 'registration')"),
)
pending = {}
for path, old, new in changes:
    source = pending.get(path, path.read_text(encoding="utf-8"))
    if new in source:
        pending[path] = source
    elif source.count(old) == 1:
        pending[path] = source.replace(old, new, 1)
    else:
        parser.error(f"Expected config assignment not found exactly once in {path}: {old}")
for path, source in pending.items():
    ast.parse(source, filename=str(path))
    if path.read_text(encoding="utf-8") != source:
        path.write_text(source, encoding="utf-8")
        print(f"Updated: {path}")
    else:
        print(f"Already configured: {path}")
print(f"Data root: {data_root}")
print(f"Output root: {output_root}")
