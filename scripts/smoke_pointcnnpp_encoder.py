#!/usr/bin/env python3
"""Real-scan pyramid, sample isolation, gradients, and optional full registration step."""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "LCR-Net"), str(ROOT / "pointelligence")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan", type=Path, default=Path("/workspace/mini_dataset/downsampled_xyzi/02/000000.npy"))
    parser.add_argument("--max-points", type=int, default=2048)
    parser.add_argument("--registration", action="store_true",
                        help="Synthetic transformed pair: full registration loss and optimizer step")
    args = parser.parse_args()
    if not 32 <= args.max_points <= 30000:
        parser.error("--max-points must be in [32,30000]")
    from experiments.lcrnet.data import precompute_data_stack_mode
    from experiments.lcrnet.config_reg import make_cfg
    from experiments.lcrnet.pointcnnpp import build_encoder
    from utils.utils.torch import to_cuda
    torch.manual_seed(7351)
    cfg = make_cfg()
    # Normally supplied by the dataset loader; this standalone smoke has none.
    cfg.neighbor_limits = [64, 65, 74, 80]
    cfg.backbone.backbone_type = "pointcnnpp"
    cfg.backbone.pointcnnpp = {"debug": True}
    scan = np.load(args.scan)[:, :3]
    idx = np.linspace(0, len(scan) - 1, min(len(scan), args.max_points), dtype=np.int64)
    a = torch.tensor(scan[idx], dtype=torch.float32)
    # Coincident samples deliberately exercise sample separation.
    points = torch.cat([a, a])
    lengths = torch.tensor([len(a), len(a)], dtype=torch.long)
    data = precompute_data_stack_mode(points, lengths, 4, cfg.backbone.init_voxel_size,
                                     cfg.backbone.init_radius, cfg.neighbor_limits)
    data["features"] = torch.ones((len(points), 1))
    data["transform"] = torch.eye(4)
    data = to_cuda(data)
    encoder = build_encoder(cfg).cuda()
    encoder.train()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    out = encoder(data["features"], data)
    stats = list(encoder.stats)
    # Separate execution must agree because normalization is per point.
    single = {"points": [], "lengths": []}
    for p, l in zip(data["points"], data["lengths"]):
        n = int(l[0])
        single["points"].append(p[:n])
        single["lengths"].append(l[:1])
    with torch.no_grad():
        isolated = encoder(data["features"][:len(a)], single)
        for both, one in zip(out, isolated):
            torch.testing.assert_close(both[:len(one)], one, rtol=2e-3, atol=2e-4)
    optimizer = torch.optim.Adam(encoder.parameters(), lr=1e-4)
    before = next(encoder.parameters()).detach().clone()
    loss = sum(x.square().mean() for x in out)
    loss.backward()
    grads = [p.grad for p in encoder.parameters() if p.grad is not None]
    if not grads or not all(torch.isfinite(g).all() for g in grads):
        raise RuntimeError("Invalid encoder gradients")
    optimizer.step()
    if torch.equal(before, next(encoder.parameters()).detach()):
        raise RuntimeError("Encoder parameter did not update")
    torch.cuda.synchronize()
    report = {"neighbor_limits": list(cfg.neighbor_limits), "encoder_shapes": [list(x.shape) for x in out], "rules": stats,
              "loss": float(loss.detach()), "parameters": sum(p.numel() for p in encoder.parameters()),
              "elapsed_seconds": time.perf_counter() - started,
              "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
              "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
              "spec": encoder.spec, "sample_isolation": "passed",
              "note": "Identical real scans form a synthetic identity pair; not validation accuracy."}
    del optimizer, out, loss, encoder, isolated, grads
    if args.registration:
        from experiments.lcrnet.model_family.LCRNet_Matching import create_model, OverallLoss_new
        cfg.coarse_matching.num_correspondences = 256
        model = create_model(cfg).cuda().train()
        criterion = OverallLoss_new(cfg).cuda()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        torch.cuda.reset_peak_memory_stats()
        before = next(model.encoder.parameters()).detach().clone()
        output = model(data)
        losses = criterion(output, data)
        loss = losses["loss"]
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite registration loss")
        loss.backward()
        if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
            raise RuntimeError("Non-finite registration gradient")
        optimizer.step()
        if torch.equal(before, next(model.encoder.parameters()).detach()):
            raise RuntimeError("Registration did not update encoder")
        torch.cuda.synchronize()
        report["registration"] = {"loss": float(loss.detach()),
             "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
             "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
