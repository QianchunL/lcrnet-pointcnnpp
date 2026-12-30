#!/usr/bin/env python3
"""Export per-pair results and headless examples for mini registration validation."""
import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "LCR-Net"))

from experiments.lcrnet.config_reg import make_cfg
from experiments.lcrnet.data import registration_collate_fn_stack_mode, build_dataloader_stack_mode
from experiments.lcrnet.datasets.loop_closure.kitti.dataset import OdometryKittiDataset
from experiments.lcrnet.loss_reg import Evaluator
from experiments.lcrnet.model_family.LCRNet_Matching import create_model
from utils.utils.torch import initialize, to_cuda

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--checkpoint", type=Path,
    default=Path("/workspace/lcrnet-output/stage1-baseline/registration/best-val-RR.pth.tar"),
)
parser.add_argument(
    "--run-dir", type=Path,
    default=Path("/workspace/lcrnet-output/stage1-baseline/registration"),
)
parser.add_argument("--limit", type=int, default=0, help="Short check, saved in pair-export-smoke/")
parser.add_argument("--overwrite", action="store_true")
parser.add_argument("--neighbor-limits", type=int, nargs=4, default=[53, 60, 68, 74],
                    help="Four limits recorded by the selected registration training run")
args = parser.parse_args()
checkpoint = args.checkpoint.resolve()
run_dir = args.run_dir.resolve()
if args.limit:
    run_dir = run_dir / "pair-export-smoke"
run_dir.mkdir(parents=True, exist_ok=True)
if not checkpoint.is_file():
    parser.error(f"Selected registration checkpoint missing: {checkpoint}")
csv_path = run_dir / "registration_pairs.csv"
if csv_path.exists() and not args.overwrite:
    parser.error(f"Output already exists: {csv_path}; pass --overwrite to rerun")

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

cfg = make_cfg()
initialize(cfg.seed, cudnn_deterministic=True)
cfg.coarse_matching.num_correspondences = 256
cfg.train.lc_text_root = "/mixed"
val_dataset = OdometryKittiDataset(
    cfg.data.dataset_root, cfg.train.lc_text_root, "val",
    point_limit=cfg.train.point_limit, use_augmentation=False,
    ground_segmentation=cfg.train.ground_segmentation,
)
if len(val_dataset) != 478:
    parser.error(f"Expected 478 fixed 02 validation pairs, got {len(val_dataset)}")
neighbor_limits = args.neighbor_limits
val_loader = build_dataloader_stack_mode(
    val_dataset, registration_collate_fn_stack_mode,
    cfg.backbone.num_stages, cfg.backbone.init_voxel_size,
    cfg.backbone.init_radius, neighbor_limits,
    batch_size=cfg.test.batch_size, num_workers=cfg.test.num_workers,
    shuffle=False, distributed=False, precompute_data=True,
)
cfg.neighbor_limits = neighbor_limits
model = create_model(cfg).cuda()
snapshot = torch.load(checkpoint, map_location="cpu", weights_only=False)
model.load_state_dict(snapshot["model"], strict=True)
model.eval()
evaluator = Evaluator(cfg).cuda()

rows = []
estimated = []
ground_truth = []
with torch.no_grad():
    for iteration, batch in enumerate(val_loader, 1):
        batch = to_cuda(batch)
        output = model(batch)
        result = evaluator(output, batch)
        row = {
            "seq_id": int(batch["seq_id"]),
            "anchor_idx": int(batch["anc_idx"]),
            "positive_idx": int(batch["pos_idx"]),
            "RRE_deg": float(result["RRE"].item()),
            "RTE_m": float(result["RTE"].item()),
            "RR_success": int(result["RR"].item()),
            "PIR": float(result["PIR"].item()),
            "IR": float(result["IR"].item()),
        }
        if row["seq_id"] != 2 or not all(math.isfinite(row[key]) for key in ("RRE_deg", "RTE_m")):
            raise RuntimeError(f"Invalid validation pair at iteration {iteration}: {row}")
        rows.append(row)
        estimated.append(output["estimated_transform"].detach().cpu().numpy())
        ground_truth.append(batch["transform"].detach().cpu().numpy())
        if iteration % 50 == 0:
            print(f"registration pairs {iteration}/{len(val_loader.dataset)}", flush=True)
        del batch, output, result
        if args.limit and iteration >= args.limit:
            break

with csv_path.open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
np.savez_compressed(
    run_dir / "registration_transforms.npz",
    seq_id=np.array([row["seq_id"] for row in rows], dtype=np.int16),
    anchor_idx=np.array([row["anchor_idx"] for row in rows], dtype=np.int32),
    positive_idx=np.array([row["positive_idx"] for row in rows], dtype=np.int32),
    estimated=np.stack(estimated),
    ground_truth=np.stack(ground_truth),
)

def sample_xy(points, rng, count=2000):
    if len(points) > count:
        points = points[rng.choice(len(points), count, replace=False)]
    return points[:, :2]

def transform_points(points, transform):
    return points @ transform[:3, :3].T + transform[:3, 3]

success_indices = [i for i, row in enumerate(rows) if row["RR_success"]]
failure_indices = [i for i, row in enumerate(rows) if not row["RR_success"]]
success = sorted(success_indices, key=lambda i: rows[i]["RTE_m"])
selected = []
if success:
    selected.append((success[len(success) // 2], "median successful pair"))
if failure_indices:
    selected.append((max(failure_indices, key=lambda i: rows[i]["RTE_m"]), "failed pair"))
elif success:
    selected.append((success[-1], "largest RTE among successes"))
if not selected:
    selected.append((0, "first pair"))

rng = np.random.default_rng(7351)
fig, axes = plt.subplots(len(selected), 2, figsize=(10, 4 * len(selected)), squeeze=False)
data_root = Path(cfg.data.dataset_root)
for row_index, (pair_index, label) in enumerate(selected):
    row = rows[pair_index]
    seq = row["seq_id"]
    anchor = np.load(data_root / "downsampled_xyzi" / f"{seq:02d}" /
                     f"{row['anchor_idx']:06d}.npy")[:, :3]
    positive = np.load(data_root / "downsampled_xyzi" / f"{seq:02d}" /
                       f"{row['positive_idx']:06d}.npy")[:, :3]
    positive_xy = sample_xy(positive, rng)
    before_xy = sample_xy(anchor, rng)
    after_xy = sample_xy(transform_points(anchor, estimated[pair_index]), rng)
    for axis, anchor_xy, title in (
        (axes[row_index, 0], before_xy, "before alignment"),
        (axes[row_index, 1], after_xy, "after estimated alignment"),
    ):
        axis.scatter(positive_xy[:, 0], positive_xy[:, 1], s=1, alpha=0.4, label="positive")
        axis.scatter(anchor_xy[:, 0], anchor_xy[:, 1], s=1, alpha=0.4, label="anchor")
        axis.set_aspect("equal", adjustable="box")
        axis.set(xlabel="x (m)", ylabel="y (m)",
                 title=f"{label}: {title}\n02 {row['anchor_idx']} → {row['positive_idx']}, "
                       f"RRE={row['RRE_deg']:.2f}°, RTE={row['RTE_m']:.2f}m")
        axis.grid(True, alpha=0.2)
axes[0, 0].legend(markerscale=5)
fig.tight_layout()
fig.savefig(run_dir / "registration_examples.png", dpi=150)
plt.close(fig)

metrics = {
    "pairs": len(rows),
    "sequence": 2,
    "RR": float(np.mean([row["RR_success"] for row in rows])),
    "RRE": float(np.mean([row["RRE_deg"] for row in rows])),
    "RTE": float(np.mean([row["RTE_m"] for row in rows])),
    "checkpoint": str(checkpoint),
    "checkpoint_epoch": int(snapshot.get("epoch", -1)),
    "checkpoint_sha256": sha256(checkpoint),
    "seed": cfg.seed,
    "neighbor_limits": neighbor_limits,
    "rre_threshold_deg": cfg.eval.rre_threshold,
    "rte_threshold_m": cfg.eval.rte_threshold,
    "examples": [{"anchor_idx": rows[i]["anchor_idx"],
                  "positive_idx": rows[i]["positive_idx"], "label": label}
                 for i, label in selected],
    "note": "02 is the fixed mini validation set used to select the checkpoint, not an independent test set.",
}
reference = checkpoint.parent / "best_checkpoint.json"
if reference.is_file() and not args.limit:
    expected = json.loads(reference.read_text())["validation_metrics"]
    metrics["delta_from_training_validation"] = {
        key: metrics[key] - expected[key] for key in ("RR", "RRE", "RTE")
    }
(run_dir / "pair_export_summary.json").write_text(json.dumps(metrics, indent=2) + "\n")
print(json.dumps(metrics, indent=2), flush=True)
print(f"Saved per-pair metrics, transforms and examples to {run_dir}", flush=True)
