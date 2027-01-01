#!/usr/bin/env python3
"""Resumable mini registration: fresh P1, train 05, select on fixed 02."""
import argparse
import copy
import csv
import hashlib
import json
import math
import pickle
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "LCR-Net"), str(ROOT / "pointelligence")]


def atomic_save(value, path):
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def write_json(value, path):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cpu_state(state):
    return {k: v.detach().cpu().clone() if torch.is_tensor(v) else copy.deepcopy(v)
            for k, v in state.items()}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def selection(row):
    return (row["val_RR"], -row["val_RTE"], -row["val_RRE"])


def publish(saved, output):
    # last.pth.tar is authoritative; regenerate derived best/CSV after a crash.
    if saved["best_model"] is not None:
        atomic_save({"epoch": saved["best_epoch"], "model": saved["best_model"],
                     "config": saved["config"], "metrics": saved["best_metrics"]},
                    output / "best-val-RR.pth.tar")
    rows = saved["history"]
    temporary = output / "metrics.csv.tmp"
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output / "metrics.csv")
    write_json({"last_completed_epoch": saved["epoch"],
                "target_epochs": saved["config"]["epochs"],
                "complete": saved["epoch"] >= saved["config"]["epochs"],
                "best_epoch": saved["best_epoch"], "best_metrics": saved["best_metrics"],
                "checkpoint": str(output / "best-val-RR.pth.tar"),
                "note": "02 selects weights; not an independent test. Smoke runs are diagnostic."},
               output / "summary.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/workspace/mini_dataset"))
    parser.add_argument("--output-root", type=Path, default=Path("/workspace/lcrnet-output/stage2-pointcnnpp"))
    parser.add_argument("--run-name", default="registration")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--max-epochs-this-run", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-batches", type=int, default=0,
                        help="Limit train/val; always use a separate _smoke directory")
    parser.add_argument("--config", type=Path, default=ROOT / "integration/pointcnnpp-default.json")
    args = parser.parse_args()
    if args.epochs < 1 or args.max_epochs_this_run < 0 or args.smoke_batches < 0:
        parser.error("Invalid epoch or smoke limit")
    if not args.run_name or Path(args.run_name).name != args.run_name or args.run_name in (".", ".."):
        parser.error("run-name must be a single directory name")
    output = args.output_root.resolve() / (args.run_name + ("_smoke" if args.smoke_batches else ""))
    baseline = Path("/workspace/lcrnet-output/stage1-baseline").resolve()
    if output == baseline or baseline in output.parents or output in baseline.parents:
        raise ValueError("Output overlaps baseline")
    if args.resume:
        if not (output / "last.pth.tar").is_file():
            raise FileNotFoundError("Resume requires last.pth.tar")
    else:
        output.mkdir(parents=True, exist_ok=False)
    if shutil.disk_usage(output).free < 3 * 2**30:
        raise RuntimeError("Less than 3 GiB free on output filesystem")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    seed_all(7351)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    from experiments.lcrnet.config_reg import make_cfg
    from experiments.lcrnet.data import registration_collate_fn_stack_mode
    from experiments.lcrnet.datasets.loop_closure.kitti.dataset import OdometryKittiDataset
    from experiments.lcrnet.model_family.LCRNet_Matching import create_model, OverallLoss_new
    from experiments.lcrnet.loss_reg import Evaluator
    from utils.utils.torch import to_cuda

    cfg = make_cfg()
    cfg.seed = 7351
    cfg.backbone.backbone_type = "pointcnnpp"
    cfg.backbone.pointcnnpp = json.loads(args.config.read_text())
    cfg.backbone.pointcnnpp["debug"] = False
    cfg.neighbor_limits = [53, 60, 68, 74]
    cfg.coarse_matching.num_correspondences = 256
    cfg.data.dataset_root = str(args.data_root.resolve())
    cfg.output_root = str(output)
    cfg.output_dir = str(output)
    for key, tail in (("snapshot_dir", "snapshots"), ("log_dir", "logs"),
                      ("event_dir", "events"), ("feature_dir", "features/registration"),
                      ("lc_feature_dir", "features/loop_closing")):
        cfg[key] = str(output / tail)
    cfg.train.lc_text_root = "/mixed"
    cfg.train.point_limit = 30000
    train = OdometryKittiDataset(
        cfg.data.dataset_root, "/mixed", "train", seq=[5], point_limit=30000,
        use_augmentation=cfg.train.use_augmentation,
        augmentation_noise=cfg.train.augmentation_noise,
        augmentation_min_scale=cfg.train.augmentation_min_scale,
        augmentation_max_scale=cfg.train.augmentation_max_scale,
        augmentation_shift=cfg.train.augmentation_shift,
        augmentation_rotation=cfg.train.augmentation_rotation,
        ground_segmentation=cfg.train.ground_segmentation)
    val = OdometryKittiDataset(
        cfg.data.dataset_root, "/mixed", "val", seq=[2], point_limit=30000,
        use_augmentation=False, ground_segmentation=cfg.train.ground_segmentation)
    if len(train) != 808 or len(val) != 478:
        raise RuntimeError(f"Expected mini records 808/478, got {len(train)}/{len(val)}")
    if "transform" not in val.metadata[0]:
        raise RuntimeError("Apply scripts/fix_lcrnet_mini_training.py to enable fixed validation transforms")
    model = create_model(cfg).cuda()
    criterion = OverallLoss_new(cfg).cuda()
    evaluator = Evaluator(cfg).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.optim.lr,
                                 weight_decay=cfg.optim.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, cfg.optim.lr_decay_steps,
                                                gamma=cfg.optim.lr_decay)
    sources = [Path(__file__).resolve()]
    sources += sorted((ROOT / "integration/pointcnnpp").glob("*.py"))
    for directory in ("experiments/lcrnet", "utils"):
        sources += sorted((ROOT / "LCR-Net" / directory).rglob("*.py"))
    config = {
        "epochs": args.epochs, "seed": cfg.seed, "batch_size": 1,
        "train_sequence": 5, "val_sequence": 2, "train_records": len(train), "val_records": len(val),
        "data_root": cfg.data.dataset_root, "pair_root": "/mixed",
        "metadata_sha256": hashlib.sha256(pickle.dumps((train.metadata, val.metadata), protocol=4)).hexdigest(),
        "encoder": model.encoder.spec, "neighbor_limits": cfg.neighbor_limits,
        "point_limit": 30000, "val_augmentation": False,
        "train_augmentation": {k: cfg.train[k] for k in (
            "use_augmentation", "augmentation_noise", "augmentation_min_scale",
            "augmentation_max_scale", "augmentation_shift", "augmentation_rotation",
            "ground_segmentation")},
        "optimizer": {"name": "Adam", "lr": cfg.optim.lr, "weight_decay": cfg.optim.weight_decay},
        "scheduler": {"step_size": cfg.optim.lr_decay_steps, "gamma": cfg.optim.lr_decay},
        "validation": {"every_epochs": 5, "rre_threshold": cfg.eval.rre_threshold,
                       "rte_threshold": cfg.eval.rte_threshold, "radius": cfg.eval.acceptance_radius,
                       "selection": "max RR; tie lower all-pair RTE, then RRE"},
        "smoke_batches": args.smoke_batches,
        "execution": "single-process sample loading/collation; no gradient accumulation; FP32",
        "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in sources},
        "torch": torch.__version__, "cuda": torch.version.cuda}
    provenance = {"git": {p: subprocess.check_output(
        ["git", "-C", str(ROOT if p == "." else ROOT / p), "rev-parse", "HEAD"],
        text=True).strip() for p in (".", "LCR-Net", "pointelligence")},
        "python": sys.version, "gpu": torch.cuda.get_device_name(0)}
    history, best_model, best_epoch, best_metrics = [], None, None, None
    start = 0
    if args.resume:
        saved = torch.load(output / "last.pth.tar", map_location="cpu", weights_only=False)
        if saved["config"] != config:
            raise RuntimeError("Resume config/source/data differs from checkpoint")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        history, best_model = saved["history"], saved["best_model"]
        best_epoch, best_metrics, start = saved["best_epoch"], saved["best_metrics"], saved["epoch"]
        if len(history) != start or history[-1]["epoch"] != start:
            raise RuntimeError("Inconsistent checkpoint history")
        restore_rng(saved["rng"])
        publish(saved, output)
        del saved
    else:
        write_json({"config": config, "provenance": provenance}, output / "config.json")
    stop = args.epochs if not args.max_epochs_this_run else min(args.epochs, start + args.max_epochs_this_run)

    def batch(dataset, index, expected_seq):
        sample = dataset[index]
        if int(sample["seq_id"]) != expected_seq:
            raise RuntimeError("Sequence mismatch")
        return to_cuda(registration_collate_fn_stack_mode(
            [sample], cfg.backbone.num_stages, cfg.backbone.init_voxel_size,
            cfg.backbone.init_radius, cfg.neighbor_limits, precompute_data=True))

    print(json.dumps({"output": str(output), "start_epoch": start, "stop_epoch": stop}), flush=True)
    for epoch in range(start + 1, stop + 1):
        if shutil.disk_usage(output).free < 3 * 2**30:
            raise RuntimeError("Less than 3 GiB free; previous complete epoch remains resumable")
        epoch_started = time.perf_counter()
        model.train()
        torch.cuda.reset_peak_memory_stats()
        loss_sums = {}
        indices = np.random.permutation(len(train))
        if args.smoke_batches:
            indices = indices[:args.smoke_batches]
        for step, index in enumerate(indices, 1):
            optimizer.zero_grad(set_to_none=True)
            data = batch(train, int(index), 5)
            prediction = model(data)
            losses = criterion(prediction, data)
            if not all(torch.isfinite(v).all() for v in losses.values()):
                raise RuntimeError(f"Non-finite train losses epoch {epoch} step {step}")
            losses["loss"].backward()
            if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
                raise RuntimeError(f"Non-finite gradients epoch {epoch} step {step}")
            optimizer.step()
            for key, value in losses.items():
                loss_sums[key] = loss_sums.get(key, 0.) + float(value.detach())
            del data, prediction, losses
            if step % 100 == 0:
                print(json.dumps({"epoch": epoch, "train_step": step, "train_steps": len(indices),
                                  "mean_loss": loss_sums["loss"] / step}), flush=True)
        torch.cuda.synchronize()
        row = {"epoch": epoch, "train_steps": len(indices), "train_loss": loss_sums["loss"] / len(indices),
               "train_components": json.dumps({k: v / len(indices) for k, v in loss_sums.items()}),
               "train_seconds": time.perf_counter() - epoch_started,
               "train_peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
               "train_peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
               "val_pairs": 0, "val_RR": None, "val_RTE": None, "val_RRE": None,
               "val_PIR": None, "val_IR": None, "val_empty_PIR": 0, "val_empty_IR": 0,
               "val_seconds": 0., "val_peak_allocated_gib": None, "val_peak_reserved_gib": None}
        optimizer.zero_grad(set_to_none=True)
        if epoch % 5 == 0 or epoch == args.epochs or args.smoke_batches:
            state = rng_state()
            seed_all(cfg.seed + 100000)  # fixed validation sampling; preserve training RNG
            model.eval()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            sums = dict(RR=0., RTE=0., RRE=0., PIR=0., IR=0.)
            count = min(len(val), args.smoke_batches) if args.smoke_batches else len(val)
            with torch.no_grad():
                for index in range(count):
                    data = batch(val, index, 2)
                    prediction = model(data)
                    metrics = evaluator(prediction, data)
                    for key in sums:
                        value = float(metrics[key])
                        if not math.isfinite(value):
                            # Undefined mean on empty correspondences: count as zero precision.
                            if key in ("PIR", "IR") and math.isnan(value):
                                row["val_empty_" + key] += 1
                                value = 0.
                            else:
                                raise RuntimeError(f"Non-finite validation metric {key}, pair {index}")
                        sums[key] += value
                    del data, prediction, metrics
                    if (index + 1) % 100 == 0:
                        print(json.dumps({"epoch": epoch, "val_pair": index + 1, "val_pairs": count}), flush=True)
            torch.cuda.synchronize()
            row.update({"val_pairs": count, **{"val_" + k: v / count for k, v in sums.items()},
                        "val_seconds": time.perf_counter() - started,
                        "val_peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                        "val_peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30})
            restore_rng(state)
            if best_metrics is None or selection(row) > selection(best_metrics):
                best_model = cpu_state(model.state_dict())
                best_epoch, best_metrics = epoch, dict(row)
        scheduler.step()
        row["epoch_seconds"] = time.perf_counter() - epoch_started
        row["next_lr"] = optimizer.param_groups[0]["lr"]
        history.append(row)
        saved = {"epoch": epoch, "model": cpu_state(model.state_dict()),
                 "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                 "rng": rng_state(), "history": history, "best_model": best_model,
                 "best_epoch": best_epoch, "best_metrics": best_metrics,
                 "config": config, "provenance": provenance}
        atomic_save(saved, output / "last.pth.tar")
        publish(saved, output)
        del saved
        print(json.dumps(row), flush=True)
    print((output / "summary.json").read_text() if history else "No epochs run", flush=True)


if __name__ == "__main__":
    main()
