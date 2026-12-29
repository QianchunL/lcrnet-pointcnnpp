#!/usr/bin/env python3
"""Run a bounded LCR-Net mini training and validation smoke test."""
import argparse
import itertools
import os
import sys
import time
from pathlib import Path

project = Path(__file__).resolve().parents[1]
source_root = project / "LCR-Net"
sys.path.insert(0, str(source_root))
os.chdir(source_root)

from experiments.lcrnet.config_reg import make_cfg
from experiments.registration.trainval_mixed import Trainer
import torch


class LimitedLoader:
    def __init__(self, loader, count):
        self.loader = loader
        self.count = min(count, len(loader))

    def __len__(self):
        return self.count

    def __iter__(self):
        return itertools.islice(iter(self.loader), self.count)


parser = argparse.ArgumentParser()
parser.add_argument("--train-batches", type=int, default=20)
parser.add_argument("--val-batches", type=int, default=10)
args = parser.parse_args()
if args.train_batches < 1 or args.val_batches < 1:
    parser.error("Batch counts must be positive")

cfg = make_cfg()
cfg.coarse_matching.num_correspondences = 256
cfg.train.lc_text_root = "/mixed"
cfg.optim.max_epoch = 1
cfg.output_root = str(Path(cfg.output_root).parent / "stage1-smoke")
cfg.output_dir = str(Path(cfg.output_root) / "registration")
cfg.snapshot_dir = str(Path(cfg.output_dir) / "snapshots")
cfg.log_dir = str(Path(cfg.snapshot_dir) / "logs")
cfg.event_dir = str(Path(cfg.snapshot_dir) / "events")
cfg.feature_dir = str(Path(cfg.output_dir) / "features/registration")
cfg.lc_feature_dir = str(Path(cfg.output_dir) / "features/loop_closing")
for directory in (cfg.snapshot_dir, cfg.log_dir, cfg.event_dir, cfg.feature_dir, cfg.lc_feature_dir):
    Path(directory).mkdir(parents=True, exist_ok=True)

started = time.perf_counter()
trainer = Trainer(cfg)
print(f"Loader setup: {time.perf_counter() - started:.1f}s", flush=True)
trainer.train_loader = LimitedLoader(trainer.train_loader, args.train_batches)
trainer.val_loader = LimitedLoader(trainer.val_loader, args.val_batches)
torch.cuda.reset_peak_memory_stats()

started = time.perf_counter()
trainer.run()
torch.cuda.synchronize()
train_seconds = time.perf_counter() - started
print(f"Training: {len(trainer.train_loader)} batches in {train_seconds:.1f}s; peak PyTorch GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
torch.cuda.reset_peak_memory_stats()

started = time.perf_counter()
trainer.inference_epoch()
torch.cuda.synchronize()
val_seconds = time.perf_counter() - started
print(f"Validation: {len(trainer.val_loader)} batches in {val_seconds:.1f}s; peak PyTorch GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
print(f"Output: {cfg.output_dir}", flush=True)
