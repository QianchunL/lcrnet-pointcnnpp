#!/usr/bin/env python3
"""Bounded P1 training smoke on augmented, real KITTI 05 pairs; no validation."""
import argparse
import json
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "LCR-Net"), str(ROOT / "pointelligence")]


def git_revision(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"],
                                   text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/workspace/mini_dataset"))
    parser.add_argument("--output-root", type=Path, default=Path("/workspace/lcrnet-output/stage2-pointcnnpp"))
    parser.add_argument("--run-name", default="real-pair-smoke-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"))
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--point-limit", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=7351)
    parser.add_argument("--config", type=Path, default=ROOT / "integration/pointcnnpp-default.json")
    args = parser.parse_args()
    if not 1 <= args.steps <= 100 or not 1024 <= args.point_limit <= 30000:
        parser.error("steps must be in [1,100], point-limit in [1024,30000]")
    if not args.run_name or Path(args.run_name).name != args.run_name or args.run_name in (".", ".."):
        parser.error("run-name must be a single directory name")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    # Refuse an explicitly supplied baseline destination as well as its children.
    output = args.output_root.resolve() / args.run_name
    baseline = Path("/workspace/lcrnet-output/stage1-baseline").resolve()
    if output == baseline or baseline in output.parents or output in baseline.parents:
        raise ValueError("Output overlaps stage1 baseline")
    output.mkdir(parents=True, exist_ok=False)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False

    from experiments.lcrnet.config_reg import make_cfg
    from experiments.lcrnet.data import registration_collate_fn_stack_mode
    from experiments.lcrnet.datasets.loop_closure.kitti.dataset import OdometryKittiDataset
    from experiments.lcrnet.model_family.LCRNet_Matching import create_model, OverallLoss_new
    from utils.utils.torch import to_cuda

    cfg = make_cfg()
    cfg.seed = args.seed
    cfg.backbone.backbone_type = "pointcnnpp"
    cfg.backbone.pointcnnpp = json.loads(args.config.read_text())
    cfg.neighbor_limits = [64, 65, 74, 80]
    cfg.coarse_matching.num_correspondences = 256
    cfg.data.dataset_root = str(args.data_root.resolve())
    cfg.output_root = str(output)
    cfg.output_dir = str(output / "registration")
    for key, tail in (("snapshot_dir", "snapshots"), ("log_dir", "logs"),
                      ("event_dir", "events"), ("feature_dir", "features/registration"),
                      ("lc_feature_dir", "features/loop_closing")):
        cfg[key] = str(output / tail)
    cfg.train.lc_text_root = "/mixed"
    cfg.train.point_limit = args.point_limit

    dataset = OdometryKittiDataset(
        cfg.data.dataset_root, cfg.train.lc_text_root, "train", seq=[5],
        point_limit=args.point_limit, use_augmentation=cfg.train.use_augmentation,
        augmentation_noise=cfg.train.augmentation_noise,
        augmentation_min_scale=cfg.train.augmentation_min_scale,
        augmentation_max_scale=cfg.train.augmentation_max_scale,
        augmentation_shift=cfg.train.augmentation_shift,
        augmentation_rotation=cfg.train.augmentation_rotation,
        ground_segmentation=cfg.train.ground_segmentation)
    if not len(dataset):
        raise RuntimeError("No 05 mixed training records")
    if not cfg.train.use_augmentation:
        raise RuntimeError("Real-pair smoke expects baseline training augmentation enabled")

    model = create_model(cfg).cuda().train()
    criterion = OverallLoss_new(cfg).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.optim.lr,
                                 weight_decay=cfg.optim.weight_decay)
    spec = model.encoder.spec
    metadata = {
        "purpose": "real 05 augmented pair training smoke; not a validation score",
        "initialization": "fresh model; no baseline checkpoint or optimizer loaded",
        "train_sequence": 5, "validation_sequence": None, "pair_root": "/mixed",
        "dataset_records": len(dataset), "seed": args.seed, "steps": args.steps,
        "point_limit": args.point_limit, "batch_size": 1, "precision": "float32",
        "neighbor_limits": cfg.neighbor_limits, "encoder": spec,
        "augmentation": {k: cfg.train[k] for k in (
            "use_augmentation", "augmentation_noise", "augmentation_min_scale",
            "augmentation_max_scale", "augmentation_shift", "augmentation_rotation",
            "ground_segmentation")},
        "optimizer": {"name": "Adam", "lr": cfg.optim.lr, "weight_decay": cfg.optim.weight_decay},
        "git": {p: git_revision(ROOT if p == "." else ROOT / p)
                for p in (".", "LCR-Net", "pointelligence")},
        "environment": {"python": sys.version, "torch": torch.__version__,
                        "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)},
        "data_root": cfg.data.dataset_root, "output": str(output)}
    (output / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"output": str(output), "records": len(dataset), "steps": args.steps}), flush=True)
    rows = []
    # Pick distinct anchor records when possible; positive partners use original dataset sampling.
    order = []
    while len(order) < args.steps:
        order.extend(np.random.permutation(len(dataset)).tolist())
    try:
        with (output / "steps.jsonl").open("x") as log:
            for step, index in enumerate(order[:args.steps], 1):
                torch.cuda.synchronize()
                started = time.perf_counter()
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.reset_peak_memory_stats()
                sample = dataset[index]
                if int(sample["seq_id"]) != 5:
                    raise RuntimeError("Unexpected non-05 training record")
                batch = registration_collate_fn_stack_mode(
                    [sample], cfg.backbone.num_stages, cfg.backbone.init_voxel_size,
                    cfg.backbone.init_radius, cfg.neighbor_limits, precompute_data=True)
                data = to_cuda(batch)
                preprocessing_seconds = time.perf_counter() - started
                before = next(model.encoder.parameters()).detach().clone()
                prediction = model(data)
                losses = criterion(prediction, data)
                loss = losses["loss"]
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss at step {step}")
                loss.backward()
                gradients = [p.grad for p in model.parameters() if p.grad is not None]
                if not gradients or not all(torch.isfinite(g).all() for g in gradients):
                    raise RuntimeError(f"Non-finite gradients at step {step}")
                grad_norm = float(torch.linalg.vector_norm(torch.stack(
                    [torch.linalg.vector_norm(g.detach()) for g in gradients])))
                optimizer.step()
                if torch.equal(before, next(model.encoder.parameters()).detach()):
                    raise RuntimeError(f"Encoder did not update at step {step}")
                torch.cuda.synchronize()
                row = {"step": step, "record_index": index,
                       "seq": int(sample["seq_id"]), "ref": int(sample["pos_idx"]),
                       "src": int(sample["anc_idx"]),
                       "lengths": [l.detach().cpu().tolist() for l in data["lengths"]],
                       "losses": {k: float(v.detach()) if torch.is_tensor(v) else float(v)
                                  for k, v in losses.items()},
                       "gradient_norm": grad_norm, "encoder_updated": True,
                       "preprocessing_seconds": preprocessing_seconds,
                       "step_seconds": time.perf_counter() - started,
                       "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                       "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                       "rules": list(model.encoder.stats)}
                rows.append(row)
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(json.dumps(row), flush=True)
                del data, batch, sample, prediction, losses, loss, gradients, before
    except Exception as exc:
        (output / "failure.json").write_text(json.dumps(
            {"completed_steps": len(rows), "error": repr(exc)}, indent=2) + "\n")
        raise
    summary = {"complete": True, "steps": len(rows), "output": str(output),
               "max_allocated_gib": max(r["peak_allocated_gib"] for r in rows),
               "max_reserved_gib": max(r["peak_reserved_gib"] for r in rows),
               "first_loss": rows[0]["losses"]["loss"], "last_loss": rows[-1]["losses"]["loss"],
               "note": "Different augmented pairs; loss need not decrease monotonically. No validation or checkpoint saved."}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
