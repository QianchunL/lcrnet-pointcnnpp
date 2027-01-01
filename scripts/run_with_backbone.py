#!/usr/bin/env python3
"""Run an existing entry with a shared backbone config, without editing server source."""
import argparse
import json
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", choices=["kpconv", "pointcnnpp"], required=True)
    parser.add_argument("--config", type=Path, help="JSON object of PointCNNEncoder keyword arguments")
    parser.add_argument("entry", type=Path)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    sys.path[:0] = [str(ROOT / "LCR-Net"), str(ROOT / "pointelligence")]
    entry = args.entry.resolve()
    from experiments.lcrnet import config_model
    original = config_model.make_cfg
    options = json.loads(args.config.read_text()) if args.config else {}
    def make_cfg():
        cfg = original()
        cfg.backbone.backbone_type = args.backbone
        cfg.backbone.pointcnnpp = options
        return cfg
    config_model.make_cfg = make_cfg
    sys.argv = [str(entry)] + args.args
    if entry.is_relative_to(ROOT / "LCR-Net"):
        os.chdir(ROOT / "LCR-Net")
    runpy.run_path(str(entry), run_name="__main__")


if __name__ == "__main__":
    main()
