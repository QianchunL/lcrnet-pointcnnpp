#!/usr/bin/env python3
"""Bounded PointCNN++ operator check on one existing KITTI mini scan.

This checks the upstream point convolution and its backward pass. It does not
test the LCR-Net encoder adapter or train a registration model.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pointelligence"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scan",
        type=Path,
        default=Path("/workspace/mini_dataset/downsampled_xyzi/02/000000.npy"),
    )
    parser.add_argument("--max-points", type=int, default=2048)
    parser.add_argument("--grid-size", type=float, default=0.3)
    args = parser.parse_args()

    if args.max_points < 1 or args.max_points > 8192:
        parser.error("--max-points must be in [1, 8192] for this bounded check")
    if args.grid_size <= 0:
        parser.error("--grid-size must be positive")
    if not args.scan.is_file():
        parser.error(f"scan does not exist: {args.scan}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the PointCNN++ operator check")

    from layers.conv import PointConv3d
    from layers.metadata import MetaData

    scan = np.load(args.scan, mmap_mode="r")
    if scan.ndim != 2 or scan.shape[1] < 3 or scan.shape[0] == 0:
        raise ValueError(f"expected a nonempty (N, >=3) scan, got {scan.shape}")
    indices = np.linspace(
        0, scan.shape[0] - 1, min(args.max_points, scan.shape[0]), dtype=np.int64
    )
    xyz = np.array(scan[indices, :3], dtype=np.float32, copy=True)
    if not np.isfinite(xyz).all():
        raise ValueError("scan coordinates contain NaN or Inf")
    points = torch.from_numpy(xyz).cuda()
    n = points.shape[0]
    sample_inds = torch.zeros(n, device="cuda", dtype=torch.long)
    sample_sizes = torch.tensor([n], device="cuda", dtype=torch.long)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    metadata = MetaData(
        points=points,
        sample_inds=sample_inds,
        sample_sizes=sample_sizes,
        grid_size=args.grid_size,
        kernel_size=(3, 3, 3),
        sort_by="k",
    )
    if metadata.i is None or metadata.i.numel() == 0:
        raise RuntimeError("no convolution triplets were built")
    features = torch.ones((n, 1), device="cuda", dtype=torch.float32, requires_grad=True)
    conv = PointConv3d(1, 16, kernel_size=3).cuda()
    output = conv(
        features,
        metadata.i,
        metadata.j,
        metadata.k,
        metadata.num_points(),
        contract=metadata.contract,
        seg_offs=metadata.seg_offs,
    )
    if output.shape != (n, 16) or not torch.isfinite(output).all():
        raise RuntimeError(f"invalid convolution output: shape={tuple(output.shape)}")
    loss = output.square().mean()
    loss.backward()
    torch.cuda.synchronize()
    if features.grad is None or not torch.isfinite(features.grad).all():
        raise RuntimeError("invalid input gradient")
    if conv.weight.grad is None or not torch.isfinite(conv.weight.grad).all():
        raise RuntimeError("invalid weight gradient")
    print(
        json.dumps(
            {
                "scan": str(args.scan),
                "scan_points": int(scan.shape[0]),
                "tested_points": n,
                "triplets": int(metadata.i.numel()),
                "output_shape": list(output.shape),
                "loss": float(loss.detach().cpu()),
                "elapsed_seconds": round(time.perf_counter() - started, 3),
                "peak_allocated_gib": round(
                    torch.cuda.max_memory_allocated() / 1024**3, 3
                ),
                "cuda_device": torch.cuda.get_device_name(0),
                "note": "PointCNN++ operator forward/backward only; no LCR-Net adapter or training.",
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
