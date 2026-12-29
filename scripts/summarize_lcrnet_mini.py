#!/usr/bin/env python3
"""Summarize a LCR-Net registration run for reproducible mini comparisons."""
import argparse
import csv
import json
import math
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing import event_accumulator

parser = argparse.ArgumentParser()
parser.add_argument("--run-dir", type=Path, default=Path("/workspace/lcrnet-output/stage1-baseline/registration"))
args = parser.parse_args()
run_dir = args.run_dir.resolve()
events = run_dir / "snapshots/events"
snapshots = run_dir / "snapshots"
if not events.is_dir():
    parser.error(f"TensorBoard event directory not found: {events}")

acc = event_accumulator.EventAccumulator(str(events), size_guidance={"scalars": 0})
acc.Reload()
tags = set(acc.Tags().get("scalars", []))
if "val/RR" not in tags:
    parser.error("No val/RR found. Run at least one full validation first.")

train_tags = sorted(tag for tag in tags if tag.startswith("train/"))
val_tags = sorted(tag for tag in tags if tag.startswith("val/"))
train_rows = [(event.step, tag, float(event.value))
              for tag in train_tags for event in acc.Scalars(tag)]
with (run_dir / "train_metrics.csv").open("w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(("global_step", "metric", "value"))
    writer.writerows(sorted(train_rows))

by_epoch = {}
for tag in val_tags:
    name = tag.removeprefix("val/")
    for event in acc.Scalars(tag):
        by_epoch.setdefault(int(event.step), {})[name] = float(event.value)
fields = ("epoch", "loss", "RR", "RRE", "RTE", "PIR", "IR")
with (run_dir / "validation_metrics.csv").open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for epoch, values in sorted(by_epoch.items()):
        writer.writerow({"epoch": epoch, **values})

eligible = [(epoch, values) for epoch, values in by_epoch.items()
            if math.isfinite(values.get("RR", float("nan")))
            and (snapshots / f"epoch-{epoch}.pth.tar").is_file()]
if not eligible:
    parser.error("No checkpoint with a finite validation RR found.")
best_epoch, best_values = max(
    eligible,
    key=lambda item: (
        item[1]["RR"],
        -item[1].get("RTE", float("inf")),
        -item[1].get("RRE", float("inf")),
        -item[1].get("loss", float("inf")),
    ),
)
best_file = run_dir / "best-val-RR.pth.tar"
shutil.copy2(snapshots / f"epoch-{best_epoch}.pth.tar", best_file)
summary = {
    "best_epoch": best_epoch,
    "selection_rule": "maximum validation RR; tie: lower RTE, RRE, loss",
    "validation_pairs": 478,
    "train_anchors": 808,
    "validation_metrics": best_values,
    "checkpoint": str(best_file),
    "note": "Mini KITTI: train sequence 05, validation sequence 02; no validation augmentation.",
}
(run_dir / "best_checkpoint.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for metric in ("train/loss", "train/c_loss", "train/g_loss"):
    if metric in tags:
        scalar = acc.Scalars(metric)
        axes[0].plot([e.step for e in scalar], [e.value for e in scalar], label=metric)
for metric in ("loss",):
    vals = [(epoch, row[metric]) for epoch, row in sorted(by_epoch.items()) if metric in row]
    if vals:
        axes[1].plot([v[0] for v in vals], [v[1] for v in vals], marker="o", label=f"val/{metric}")
axes[0].set(xlabel="Training step", ylabel="Loss", title="Training loss")
axes[1].set(xlabel="Epoch", ylabel="Loss", title="Validation loss")
for ax in axes:
    ax.grid(True, alpha=0.25)
    ax.legend()
fig.tight_layout()
fig.savefig(run_dir / "loss_curves.png", dpi=150)
plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
for ax, metric in zip(axes, ("RR", "RRE", "RTE")):
    vals = [(epoch, row[metric]) for epoch, row in sorted(by_epoch.items()) if metric in row]
    if vals:
        ax.plot([v[0] for v in vals], [v[1] for v in vals], marker="o")
    ax.set(xlabel="Epoch", ylabel=metric, title=f"Validation {metric}")
    ax.grid(True, alpha=0.25)
fig.tight_layout()
fig.savefig(run_dir / "validation_curves.png", dpi=150)
plt.close(fig)
print(json.dumps(summary, indent=2, ensure_ascii=False))
print(f"Saved metrics and plots to {run_dir}")
