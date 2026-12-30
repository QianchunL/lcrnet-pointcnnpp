#!/usr/bin/env python3
"""Verify and summarize a completed mini KITTI retrieval run."""
import argparse
import csv
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--training-commit", required=True,
                    help="Superproject HEAD recorded when retrieval training started")
parser.add_argument("--log-file", type=Path, default=None)
parser.add_argument(
    "--run-dir", type=Path,
    default=Path("/workspace/lcrnet-output/stage1-baseline/loop_detection_resumable"),
)
args = parser.parse_args()
run_dir = args.run_dir.resolve()
summary = json.loads((run_dir / "summary.json").read_text())
if summary.get("complete") is not True:
    parser.error("Retrieval run is not complete; wait for all target epochs.")

with (run_dir / "metrics.csv").open(newline="") as stream:
    records = list(csv.DictReader(stream))
if not records:
    parser.error("No retrieval metrics found.")
rows = []
for record in records:
    row = {
        "epoch": int(record["epoch"]),
        "train_loss": float(record["train_loss"]),
        "val_loss": float(record["val_loss"]),
        "val_sampled_rank1": float(record["val_sampled_rank1"]),
        "train_records": int(record["train_records"]),
        "val_records": int(record["val_records"]),
        "epoch_seconds": float(record["epoch_seconds"]),
    }
    if not all(math.isfinite(row[key]) for key in
               ("train_loss", "val_loss", "val_sampled_rank1", "epoch_seconds")):
        parser.error(f"Non-finite metric at epoch {row['epoch']}")
    if not 0 <= row["val_sampled_rank1"] <= 1:
        parser.error(f"Invalid sampled rank-1 at epoch {row['epoch']}")
    rows.append(row)
if [row["epoch"] for row in rows] != list(range(1, summary["target_epochs"] + 1)):
    parser.error("Metrics do not contain each target epoch exactly once.")
if any(row["train_records"] != summary["config"]["train_records"] or
       row["val_records"] != summary["config"]["val_records"] for row in rows):
    parser.error("Dataset record counts changed during training.")

best_row = max(rows, key=lambda row: (row["val_sampled_rank1"], -row["val_loss"]))
best_path = Path(summary["best_retrieval_checkpoint"])
last_path = Path(summary["last_resume_checkpoint"])
registration_path = Path(summary["selected_registration_checkpoint"])
for path in (best_path, last_path, registration_path):
    if not path.is_file():
        parser.error(f"Required checkpoint missing: {path}")

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

if sha256(registration_path) != summary["registration_sha256"]:
    parser.error("Selected registration checkpoint no longer matches its recorded SHA-256.")
best_snapshot = torch.load(best_path, map_location="cpu", weights_only=False)
if int(best_snapshot["epoch"]) != best_row["epoch"]:
    parser.error("Best checkpoint epoch disagrees with validation selection.")
if best_snapshot["registration_sha256"] != summary["registration_sha256"]:
    parser.error("Best retrieval checkpoint came from another registration encoder.")
if abs(best_snapshot["metrics"]["val_sampled_rank1"] - best_row["val_sampled_rank1"]) > 1e-10:
    parser.error("Best checkpoint metric disagrees with the CSV.")
last_snapshot = torch.load(last_path, map_location="cpu", weights_only=False)
if int(last_snapshot["epoch"]) != summary["target_epochs"]:
    parser.error("Last resume checkpoint is not at the target epoch.")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
epochs = [row["epoch"] for row in rows]
axes[0].plot(epochs, [row["train_loss"] for row in rows], marker="o", label="train triplet loss")
axes[0].plot(epochs, [row["val_loss"] for row in rows], marker="o", label="val triplet loss")
axes[0].set(xlabel="Epoch", ylabel="Loss", title="Mini retrieval loss")
axes[0].legend()
axes[1].plot(epochs, [row["val_sampled_rank1"] for row in rows], marker="o")
axes[1].axvline(best_row["epoch"], color="gray", linestyle="--", alpha=0.6)
axes[1].set(xlabel="Epoch", ylabel="Sampled rank-1", title="02 validation candidates")
for axis in axes:
    axis.grid(True, alpha=0.25)
    axis.set_xticks(epochs)
fig.tight_layout()
fig.savefig(run_dir / "retrieval_curves.png", dpi=150)
plt.close(fig)

result = {
    "best_epoch": best_row["epoch"],
    "selection_rule": summary["selection_rule"],
    "best_validation_metrics": {
        "sampled_rank1": best_row["val_sampled_rank1"],
        "triplet_loss": best_row["val_loss"],
    },
    "train_records": best_row["train_records"],
    "validation_records": best_row["val_records"],
    "total_train_and_validation_hours": round(sum(row["epoch_seconds"] for row in rows) / 3600, 3),
    "registration_checkpoint_sha256": summary["registration_sha256"],
    "retrieval_checkpoint": str(best_path),
    "retrieval_checkpoint_sha256": sha256(best_path),
    "last_resume_checkpoint_sha256": sha256(last_path),
    "note": summary["validation_note"],
}
(run_dir / "retrieval_best.json").write_text(json.dumps(result, indent=2) + "\n")

def command(*parts, cwd=ROOT):
    completed = subprocess.run(parts, cwd=cwd, text=True, capture_output=True, check=True)
    return completed.stdout

lcr_root = ROOT / "LCR-Net"
subprocess.run(["git", "cat-file", "-e", args.training_commit + "^{commit}"],
               cwd=ROOT, check=True)
subprocess.run(["git", "diff", "--quiet", args.training_commit, "HEAD", "--",
                "scripts/lcrnet_retrieval_mini.py"], cwd=ROOT, check=True)
provenance = run_dir / "provenance"
provenance.mkdir(exist_ok=True)
local_patch = command("git", "diff", "HEAD", "--binary", cwd=lcr_root)
(provenance / "lcrnet_local.patch").write_text(local_patch)
for name in ("config_model.py", "config_ld.py", "config_reg.py"):
    shutil.copy2(lcr_root / "experiments/lcrnet" / name, provenance / name)
shutil.copy2(ROOT / "scripts/lcrnet_retrieval_mini.py", provenance / "lcrnet_retrieval_mini.py")
if args.log_file is not None:
    if not args.log_file.is_file():
        parser.error(f"Training log missing: {args.log_file}")
    shutil.copy2(args.log_file, provenance / "retrieval-training.log")
(provenance / "pip-freeze.txt").write_text(command(sys.executable, "-m", "pip", "freeze"))
gpu_info = subprocess.run(["nvidia-smi"], text=True, capture_output=True)
(provenance / "nvidia-smi.txt").write_text(gpu_info.stdout if gpu_info.returncode == 0 else gpu_info.stderr)
versions = {
    "training_superproject_commit": args.training_commit,
    "summarizer_superproject_commit": command("git", "rev-parse", "HEAD").strip(),
    "lcrnet_submodule_commit": command("git", "rev-parse", "HEAD", cwd=lcr_root).strip(),
    "superproject_status": command("git", "status", "--short"),
    "lcrnet_status": command("git", "status", "--short", cwd=lcr_root),
    "python": sys.version,
    "torch": torch.__version__,
    "torch_cuda": torch.version.cuda,
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "feature_manifest": summary["feature_manifest"],
    "feature_dtype": summary["feature_dtype"],
    "run_dir": str(run_dir),
}
(provenance / "versions.json").write_text(json.dumps(versions, indent=2) + "\n")
print(json.dumps(result, indent=2))
print(f"Saved retrieval curves and provenance to {run_dir}")
