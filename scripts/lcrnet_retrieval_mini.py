#!/usr/bin/env python3
"""Mini KITTI retrieval baseline using a selected LCR-Net registration encoder.

Run from the superproject root. This script does not edit the LCR-Net submodule.
The validation metric is ranking among sampled same-sequence candidates, not
the paper's full KITTI retrieval AUC.
"""
import argparse
import csv
import hashlib
import json
import random
import re
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
LCR_ROOT = ROOT / "LCR-Net"
sys.path[:0] = [str(ROOT), str(LCR_ROOT), str(ROOT / "pointelligence")]
from integration.retrieval_cache import cache_root, check_manifest, capacity

from experiments.lcrnet.config_ld import make_cfg
from experiments.lcrnet.data import (
    all_collate_fn_stack_mode,
    build_dataloader_stack_mode,
    train_loop_detection_collate_fn_stack_mode_halfonline,
)
from experiments.lcrnet.adan import Adan
from experiments.loop_detection.preextract.LCRNet_backbone import create_model as create_backbone
from utils.utils.torch import to_cuda

NEIGHBOR_LIMITS = [64, 65, 74, 80]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def selected_checkpoint(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Selected registration checkpoint is missing: {path}")
    return path, sha256(path)



def configure_encoder(cfg, checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    extra = state["model"].get("encoder._extra_state")
    if extra is None:
        cfg.backbone.backbone_type = "kpconv"
        cfg.retrieval_descriptor = None
        return
    if state.get("config", {}).get("smoke_batches"):
        raise RuntimeError("Cannot use a smoke registration checkpoint")
    cfg.backbone.backbone_type = "pointcnnpp"
    cfg.backbone.pointcnnpp = {key: extra[key] for key in ("radii", "cross_radii", "widths", "blocks")}
    cfg.backbone.pointcnnpp["debug"] = False
    installed = LCR_ROOT / "experiments/lcrnet/pointcnnpp"
    sources = {}
    for name in ("encoder.py", "factory.py"):
        if sha256(installed / name) != sha256(ROOT / "integration/pointcnnpp" / name):
            raise RuntimeError("Re-run scripts/install_pointcnnpp_adapter.py after git pull")
        sources[name] = sha256(installed / name)
    cfg.retrieval_descriptor = {
        "backbone_type": "pointcnnpp", "spec": extra, "encoder_sources": sources,
        "data_source": sha256(LCR_ROOT / "experiments/lcrnet/data.py"),
        "torch": torch.__version__, "point_limit": None,
        "voxel_size": cfg.backbone.init_voxel_size, "radius": cfg.backbone.init_radius,
        "stages": cfg.backbone.num_stages, "neighbor_limits": NEIGHBOR_LIMITS,
        "sequences": [2, 5], "augmentation": False, "ground_segmentation": False}
    print(json.dumps({"backbone_type": "pointcnnpp", "registration_epoch": state["epoch"]}), flush=True)


def feature_dataset(cfg):
    from experiments.lcrnet.datasets.loop_detection.kitti.dataset_overlap_online import OdometryKittiPairDataset
    return OdometryKittiPairDataset(
        str(cfg.data.dataset_root), "all", seq=[2, 5], point_limit=None,
        use_augmentation=False, ground_segmentation=False, pre_load=False)


def storage_report(cfg, checkpoint_hash, dtype, dataset=None):
    dataset = feature_dataset(cfg) if dataset is None else dataset
    root = feature_root(Path(cfg.data.dataset_root), checkpoint_hash, dtype, cfg.get("retrieval_descriptor"))
    expected, samples = {}, {}
    for record in dataset.metadata:
        seq = str(int(record["seq_id"]))
        expected[seq] = expected.get(seq, 0) + 1
    for seq in expected:
        samples[seq] = [p.stat().st_size for p in (root / seq).glob("*.npz")
                        if not p.name.endswith(".tmp.npz")]
    existing = root
    while not existing.exists():
        existing = existing.parent
    report = capacity(expected, samples, shutil.disk_usage(existing).free)
    report.update({"feature_root": str(root), "expected_frames": expected,
                   "cached_frames": {k: len(v) for k, v in samples.items()}})
    print(json.dumps(report, indent=2), flush=True)
    return report


def load_registration_encoder(model, checkpoint):
    # Only a checkpoint produced by this project's registration run should be used.
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    weights = state["model"]
    encoder = {key[len("encoder."):]: value for key, value in weights.items()
               if key.startswith("encoder.")}
    if not encoder:
        raise ValueError("No encoder.* tensors in registration checkpoint")
    model.encoder.load_state_dict(encoder, strict=True)
    return int(state.get("epoch", -1))


def annotation_dir(data_root):
    return data_root / "overlap" / "overlap-based_gt_pairs"


def prepare_annotations(data_root):
    archive = LCR_ROOT / "assets/data/kitti/loop_detection/overlap/overlap-based_gt_pairs.zip"
    if not archive.is_file():
        raise FileNotFoundError(f"Upstream overlap archive is missing: {archive}")
    target = annotation_dir(data_root)
    target.mkdir(parents=True, exist_ok=True)
    counts = {2: 0, 5: 0}
    with zipfile.ZipFile(archive) as source:
        for item in source.infolist():
            name = Path(item.filename).name
            match = re.fullmatch(r"([25])_[0-9]+[.]npz", name)
            if not match:
                continue
            seq = int(match.group(1))
            dest = target / name
            if not dest.exists():
                with source.open(item) as inp, open(dest, "wb") as out:
                    for chunk in iter(lambda: inp.read(1024 * 1024), b""):
                        out.write(chunk)
            counts[seq] += 1
    if not all(counts.values()):
        raise RuntimeError(f"Overlap archive has no 02 or 05 records: {counts}")
    print(json.dumps({"annotation_dir": str(target), "records": counts}, indent=2))


def feature_root(data_root, checkpoint_hash, feature_dtype, descriptor=None):
    return cache_root(data_root, checkpoint_hash, feature_dtype, descriptor)


def make_loader(dataset, collate, cfg, batch_size, workers, shuffle):
    return build_dataloader_stack_mode(
        dataset, collate, cfg.backbone.num_stages,
        cfg.backbone.init_voxel_size, cfg.backbone.init_radius,
        NEIGHBOR_LIMITS, batch_size=batch_size, num_workers=workers,
        shuffle=shuffle, distributed=False, precompute_data=True,
    )


def preextract(cfg, checkpoint, checkpoint_hash, workers, limit, feature_dtype):
    from experiments.lcrnet.datasets.loop_detection.kitti.dataset_overlap_online import (
        OdometryKittiPairDataset,
    )

    data_root = Path(cfg.data.dataset_root)
    out_root = feature_root(data_root, checkpoint_hash, feature_dtype, cfg.get("retrieval_descriptor"))
    manifest = out_root / "manifest.json"
    if manifest.exists():
        old = json.loads(manifest.read_text())
        check_manifest(old, checkpoint_hash, feature_dtype, cfg.get("retrieval_descriptor"))
        if old.get("complete") and limit:
            print(json.dumps(old, indent=2), flush=True)
            storage_report(cfg, checkpoint_hash, feature_dtype)
            return

    dataset = OdometryKittiPairDataset(
        str(data_root), "all", seq=[2, 5], point_limit=None,
        use_augmentation=False, ground_segmentation=False, pre_load=False,
    )
    if cfg.get("retrieval_descriptor") is not None and not limit:
        report = storage_report(cfg, checkpoint_hash, feature_dtype, dataset)
        if not report["estimated_fits"]:
            raise RuntimeError("Run --limit 20 pilot across both sequences and review disk space before full extraction")
    extraction_dataset = dataset
    if cfg.get("retrieval_descriptor") is not None and limit:
        # Spread pilot frames across sequences and time instead of the first contiguous frames.
        selected = np.unique(np.linspace(0, len(dataset) - 1, min(limit, len(dataset)), dtype=np.int64))
        extraction_dataset = torch.utils.data.Subset(dataset, selected.tolist())
    loader = make_loader(extraction_dataset, all_collate_fn_stack_mode, cfg, 1, workers, False)
    torch.cuda.synchronize()
    extraction_started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    model = create_backbone(cfg).cuda()
    epoch = load_registration_encoder(model, checkpoint)
    model.eval()
    counts = {2: 0, 5: 0}
    processed = 0
    with torch.no_grad():
        for batch in loader:
            seq = int(batch["seq_id"])
            idx = int(batch["idx"])
            output = out_root / str(seq) / f"{seq}_{idx}.npz"
            if not output.exists():
                if shutil.disk_usage(out_root if out_root.exists() else data_root).free < 4 * 1024 ** 3:
                    raise RuntimeError("Less than 4 GiB free; stop feature extraction and add storage")
                output.parent.mkdir(parents=True, exist_ok=True)
                result = model(to_cuda(batch))
                feats = result["feats"].detach().cpu().numpy()
                if feats.ndim != 2 or feats.shape[1] != 1024 or not np.isfinite(feats).all():
                    raise RuntimeError(f"Invalid encoder features for {seq}:{idx}: {feats.shape}")
                stored = feats.astype(np.float16 if feature_dtype == "float16" else np.float32)
                if not np.isfinite(stored).all():
                    raise RuntimeError(f"Feature overflow for {seq}:{idx}")
                temporary = output.with_name(output.stem + ".tmp.npz")
                np.savez_compressed(temporary, feats=stored)
                temporary.replace(output)
            counts[seq] += 1
            processed += 1
            if processed % 100 == 0:
                print(f"preextract {processed}/{len(dataset)}", flush=True)
            if limit and processed >= limit:
                break
    complete = processed == len(dataset)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - extraction_started
    details = {
        "registration_checkpoint": str(checkpoint),
        "registration_sha256": checkpoint_hash,
        "registration_epoch": epoch,
        "feature_dtype": feature_dtype,
        "training_dtype": "float32",
        "sequences": [2, 5],
        "frames_seen": counts,
        "complete": complete,
        "feature_root": str(out_root),
    }
    if cfg.get("retrieval_descriptor") is not None:
        details.update({"encoder_descriptor": cfg.retrieval_descriptor,
                        "elapsed_seconds": elapsed,
                        "rough_full_extraction_hours": elapsed / max(processed, 1) * len(dataset) / 3600,
                        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30})
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(details, indent=2) + "\n")
    print(json.dumps(details, indent=2))
    if cfg.get("retrieval_descriptor") is not None:
        storage_report(cfg, checkpoint_hash, feature_dtype, dataset)


class MiniOverlapDataset(Dataset):
    def __init__(self, data_root, features, seq, pos_num, neg_num, augment):
        self.data_root = data_root
        self.features = features
        self.seq = seq
        self.pos_num = pos_num
        self.neg_num = neg_num
        self.augment = augment
        files = sorted(annotation_dir(data_root).glob(f"{seq}_*.npz"))
        self.records = []
        for path in files:
            with np.load(path) as record:
                positives = np.asarray(record["pos_idxs"]).astype(int).reshape(-1)
                negatives = np.asarray(record["neg_idxs"]).astype(int).reshape(-1)
                if len(positives) and len(negatives):
                    record_seq = int(record["seq_id"])
                    if record_seq != seq:
                        raise ValueError(f"Sequence mismatch in {path}")
                    self.records.append((int(record["anc_idx"]), positives, negatives))
        if not self.records:
            raise RuntimeError(f"No usable overlap triplets for sequence {seq} in {annotation_dir(data_root)}")

    def __len__(self):
        return len(self.records)

    def read_feature(self, idx):
        path = self.features / str(self.seq) / f"{self.seq}_{idx}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Pre-extracted feature is missing: {path}")
        with np.load(path) as item:
            features = item["feats"].astype(np.float32)
        if features.ndim != 2 or features.shape[1] != 1024:
            raise ValueError(f"Unexpected feature shape in {path}: {features.shape}")
        return features

    def __getitem__(self, item):
        anchor, positives, negatives = self.records[item]
        rng = np.random if self.augment else np.random.default_rng(7351 + anchor)
        pos_ids = rng.choice(positives, self.pos_num, replace=len(positives) < self.pos_num)
        neg_ids = rng.choice(negatives, self.neg_num, replace=len(negatives) < self.neg_num)
        point_file = self.data_root / "downsampled_xyzi" / f"{self.seq:02d}" / f"{anchor:06d}.npy"
        points = np.load(point_file)[:, :3].astype(np.float32)
        if self.augment:
            if len(points) > 30000:
                points = points[rng.choice(len(points), 30000, replace=False)]
            from utils.utils.pointcloud import random_sample_yaw
            points = points + (rng.random(points.shape) - 0.5) * 0.01
            points = points @ random_sample_yaw(1.0).T
            points *= rng.uniform(0.8, 1.2)
            points += rng.uniform(-2.0, 2.0, 3)
        pos = [self.read_feature(int(idx)) for idx in pos_ids]
        neg = [self.read_feature(int(idx)) for idx in neg_ids]
        return {
            "seq_id": self.seq,
            "idx": anchor,
            "anc_points": np.ascontiguousarray(points, dtype=np.float32),
            "anc_lengths": np.array([len(points)], dtype=np.int64),
            "anc_feats": np.ones((len(points), 1), dtype=np.float32),
            "pos_feats": np.concatenate(pos),
            "pos_lengths": np.array([len(x) for x in pos], dtype=np.int64),
            "neg_feats": np.concatenate(neg),
            "neg_lengths": np.array([len(x) for x in neg], dtype=np.int64),
            "pos_num": self.pos_num,
            "neg_num": self.neg_num,
        }


def sampled_rank1(output):
    anchor = output["anc_global"]
    positives = output["pos_global"]
    negatives = output["neg_global"]
    pos_dist = ((positives - anchor) ** 2).sum(-1).min(-1).values
    neg_dist = ((negatives - anchor) ** 2).sum(-1).min(-1).values
    return (pos_dist < neg_dist).float().mean().item()


def atomic_torch_save(value, path):
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def write_history(path, history):
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[-1]))
        writer.writeheader()
        writer.writerows(history)
    temporary.replace(path)


def train(cfg, checkpoint, checkpoint_hash, args):
    from experiments.lcrnet.model_family.LCRNet_GlobalDescrition import (
        TripletLoss,
        create_model as create_retrieval_model,
    )

    if args.epochs < 1 or args.max_epochs_this_run < 0:
        raise ValueError("--epochs must be positive and --max-epochs-this-run cannot be negative")
    data_root = Path(cfg.data.dataset_root)
    features = feature_root(data_root, checkpoint_hash, args.feature_dtype, cfg.get("retrieval_descriptor"))
    manifest = features / "manifest.json"
    if not manifest.is_file():
        raise RuntimeError(f"Complete feature extraction is required: {manifest}")
    feature_info = json.loads(manifest.read_text())
    check_manifest(feature_info, checkpoint_hash, args.feature_dtype, cfg.get("retrieval_descriptor"))
    if not feature_info.get("complete"):
        raise RuntimeError(f"Feature extraction is incomplete: {manifest}")
    stored_dtype = feature_info["feature_dtype"]
    if stored_dtype == "float16 on disk, float32 during retrieval training":
        stored_dtype = "float16"  # Manifest written before the dtype CLI was added.
    if feature_info["registration_sha256"] != checkpoint_hash or stored_dtype != args.feature_dtype:
        raise RuntimeError("Feature manifest does not match checkpoint and dtype")

    train_set = MiniOverlapDataset(data_root, features, 5, args.pos_num, args.neg_num, True)
    val_set = MiniOverlapDataset(data_root, features, 2, args.pos_num, args.neg_num, False)
    train_loader = make_loader(train_set, train_loop_detection_collate_fn_stack_mode_halfonline,
                               cfg, args.batch_size, args.workers, True)
    val_loader = make_loader(val_set, train_loop_detection_collate_fn_stack_mode_halfonline,
                             cfg, 1, args.workers, False)

    # Seed before initializing the NetVLAD head, not just before the first batch.
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    cfg.train_mode = "half"
    model = create_retrieval_model(cfg).cuda()
    registration_epoch = load_registration_encoder(model, checkpoint)
    for param in model.encoder.parameters():
        param.requires_grad_(False)
    optimizer = Adan(model.netvlad.parameters(), lr=cfg.optimadan.lr,
                     weight_decay=cfg.optimadan.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, cfg.optim.lr_decay_steps, gamma=cfg.optim.lr_decay)
    loss_fn = TripletLoss(cfg.triplet_loss.margin).cuda()

    run_name = args.run_name
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_name):
        raise ValueError("--run-name must be a single directory name")
    if args.smoke_batches:
        run_name += "_smoke"
    if args.feature_dtype == "float32":
        run_name += "_fp32"
    out_dir = Path(cfg.output_root) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    last_path = out_dir / "last.pth.tar"
    best_path = out_dir / "best-val-sampled-rank1.pth.tar"
    metrics_path = out_dir / "metrics.csv"
    config = {
        "registration_sha256": checkpoint_hash,
        "feature_dtype": args.feature_dtype,
        "batch_size": args.batch_size,
        "workers": args.workers,
        "pos_num": args.pos_num,
        "neg_num": args.neg_num,
        "smoke_batches": args.smoke_batches,
        "train_records": len(train_set),
        "val_records": len(val_set),
        "seed": cfg.seed,
        "neighbor_limits": NEIGHBOR_LIMITS,
    }

    if cfg.get("retrieval_descriptor") is not None:
        config["encoder_descriptor"] = cfg.retrieval_descriptor
        config["target_epochs"] = args.epochs
        if len(train_set) != 2700 or len(val_set) != 4450:
            raise RuntimeError("P1 retrieval records must match B0: 2700 train / 4450 validation")
    history = []
    best_score = (-1.0, float("-inf"))
    start_epoch = 0
    if args.resume:
        if not last_path.is_file():
            raise FileNotFoundError(f"No complete-epoch resume checkpoint: {last_path}")
        saved = torch.load(last_path, map_location="cpu", weights_only=False)
        if saved["config"] != config:
            raise RuntimeError("Resume config differs from the saved run")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        history = saved["history"]
        start_epoch = int(saved["epoch"])
        if len(history) != start_epoch or int(history[-1]["epoch"]) != start_epoch:
            raise RuntimeError("Resume history and checkpoint epoch disagree")
        best_score = tuple(saved["best_score"])
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
        np.random.set_state(saved["numpy_rng"])
        random.setstate(saved["python_rng"])
        print(f"Resuming {run_name} after epoch {start_epoch}", flush=True)
    elif last_path.exists() or metrics_path.exists() or best_path.exists():
        raise FileExistsError(f"Run directory already contains results: {out_dir}. Use --resume or another --run-name.")

    stop_epoch = args.epochs
    if args.max_epochs_this_run:
        stop_epoch = min(stop_epoch, start_epoch + args.max_epochs_this_run)
    print(json.dumps({"run_dir": str(out_dir), "start_epoch": start_epoch,
                      "stop_epoch_this_run": stop_epoch, "target_epochs": args.epochs,
                      "train_records": len(train_set), "val_records": len(val_set)}), flush=True)
    for current_epoch in range(start_epoch + 1, stop_epoch + 1):
        epoch_start = time.perf_counter()
        if cfg.get("retrieval_descriptor") is not None:
            torch.cuda.reset_peak_memory_stats()
        model.train()
        model.encoder.eval()
        train_losses = []
        for step, batch in enumerate(train_loader, 1):
            optimizer.zero_grad(set_to_none=True)
            output = model(to_cuda(batch))
            loss = loss_fn(output)["loss"]
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite train loss at epoch {current_epoch}, batch {step}")
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
            if step % 250 == 0:
                print(f"epoch {current_epoch} train {step}/{len(train_loader)} "
                      f"elapsed={time.perf_counter() - epoch_start:.0f}s", flush=True)
            if args.smoke_batches and step >= args.smoke_batches:
                break
        scheduler.step()
        model.eval()
        val_losses = []
        ranks = []
        with torch.no_grad():
            for step, batch in enumerate(val_loader, 1):
                # The upstream model emits triplets only in its training branch.
                # Keep children in eval mode while selecting that branch.
                model.training = True
                try:
                    output = model(to_cuda(batch))
                finally:
                    model.training = False
                val_loss = loss_fn(output)["loss"]
                if not torch.isfinite(val_loss):
                    raise RuntimeError(f"Non-finite val loss at epoch {current_epoch}, batch {step}")
                val_losses.append(val_loss.item())
                ranks.append(sampled_rank1(output))
                if step % 250 == 0:
                    print(f"epoch {current_epoch} val {step}/{len(val_loader)} "
                          f"elapsed={time.perf_counter() - epoch_start:.0f}s", flush=True)
                if args.smoke_batches and step >= args.smoke_batches:
                    break
        row = {
            "epoch": current_epoch,
            "train_loss": float(np.mean(train_losses)),
            "val_loss": float(np.mean(val_losses)),
            "val_sampled_rank1": float(np.mean(ranks)),
            "train_records": len(train_set),
            "val_records": len(val_set),
            "epoch_seconds": round(time.perf_counter() - epoch_start, 2),
        }
        if cfg.get("retrieval_descriptor") is not None:
            torch.cuda.synchronize()
            row["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
            row["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
        mean_epoch_seconds = (sum(item["epoch_seconds"] for item in history)
                              + row["epoch_seconds"]) / (len(history) + 1)
        row["estimated_remaining_hours"] = round(
            mean_epoch_seconds * (args.epochs - current_epoch) / 3600, 2)
        history.append(row)
        score = (row["val_sampled_rank1"], -row["val_loss"])
        if score > best_score:
            best_score = score
            atomic_torch_save(
                {"epoch": current_epoch, "model": model.state_dict(),
                 "registration_sha256": checkpoint_hash, "metrics": row, "config": config},
                best_path,
            )
        # Save model, optimizer, scheduler, history and RNG states at every
        # completed epoch. An interrupted epoch is repeated on the next run.
        atomic_torch_save(
            {"epoch": current_epoch, "model": model.state_dict(),
             "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
             "history": history, "best_score": best_score, "config": config,
             "torch_rng": torch.get_rng_state(),
             "cuda_rng": torch.cuda.get_rng_state_all(),
             "numpy_rng": np.random.get_state(), "python_rng": random.getstate()},
            last_path,
        )
        write_history(metrics_path, history)
        print(json.dumps(row), flush=True)

    summary = {
        "selected_registration_checkpoint": str(checkpoint),
        "selected_registration_epoch": registration_epoch,
        "registration_sha256": checkpoint_hash,
        "feature_manifest": str(manifest),
        "feature_dtype": args.feature_dtype,
        "train_sequence": 5,
        "validation_sequence": 2,
        "validation_metric": "sampled rank-1: nearest positive closer than nearest sampled negative",
        "selection_rule": "highest validation sampled rank-1; tie: lower validation loss",
        "validation_note": "Fixed 02 overlap records and candidate sampling; not full-sequence recall or paper AUC.",
        "best_retrieval_checkpoint": str(best_path),
        "last_resume_checkpoint": str(last_path),
        "best_val_sampled_rank1": best_score[0],
        "last_completed_epoch": history[-1]["epoch"] if history else 0,
        "target_epochs": args.epochs,
        "complete": bool(history and history[-1]["epoch"] >= args.epochs),
        "smoke_batches": args.smoke_batches,
        "config": config,
    }
    summary_path = out_dir / "summary.json"
    temporary = summary_path.with_name(summary_path.name + ".tmp")
    temporary.write_text(json.dumps(summary, indent=2) + "\n")
    temporary.replace(summary_path)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/workspace/mini_dataset"))
    parser.add_argument("--output-root", type=Path, default=None)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("prepare")
    extract = subparsers.add_parser("preextract")
    extract.add_argument("--checkpoint", type=Path, required=True)
    extract.add_argument("--feature-dtype", choices=("float16", "float32"), default="float16")
    extract.add_argument("--workers", type=int, default=2)
    extract.add_argument("--limit", type=int, default=0, help="Limited check; leaves an incomplete manifest")
    fitting = subparsers.add_parser("train")
    fitting.add_argument("--checkpoint", type=Path, required=True)
    fitting.add_argument("--feature-dtype", choices=("float16", "float32"), default="float16")
    fitting.add_argument("--epochs", type=int, default=10)
    fitting.add_argument("--batch-size", type=int, default=1)
    fitting.add_argument("--workers", type=int, default=2)
    fitting.add_argument("--pos-num", type=int, default=3)
    fitting.add_argument("--neg-num", type=int, default=3)
    fitting.add_argument("--smoke-batches", type=int, default=0)
    fitting.add_argument("--run-name", default="loop_detection")
    fitting.add_argument("--resume", action="store_true")
    fitting.add_argument("--max-epochs-this-run", type=int, default=0,
                         help="Stop after this many complete epochs; 0 means run to target")
    space = subparsers.add_parser("space")
    space.add_argument("--checkpoint", type=Path, required=True)
    space.add_argument("--feature-dtype", choices=("float16", "float32"), default="float16")
    args = parser.parse_args()
    if getattr(args, "limit", 0) < 0 or getattr(args, "workers", 0) < 0:
        parser.error("limit and workers cannot be negative")
    cfg = make_cfg()
    cfg.data.dataset_root = str(args.data_root.resolve())
    if args.output_root is not None:
        cfg.output_root = str(args.output_root.resolve())
    if args.command == "prepare":
        prepare_annotations(args.data_root.resolve())
    else:
        checkpoint, digest = selected_checkpoint(args.checkpoint)
        configure_encoder(cfg, checkpoint)
        if cfg.get("retrieval_descriptor") is not None:
            if args.output_root is None:
                cfg.output_root = "/workspace/lcrnet-output/stage2-pointcnnpp"
            destination = Path(cfg.output_root).resolve()
            baseline = Path("/workspace/lcrnet-output/stage1-baseline").resolve()
            if destination == baseline or baseline in destination.parents or destination in baseline.parents:
                raise ValueError("P1 output overlaps baseline")
        if args.command == "space":
            storage_report(cfg, digest, args.feature_dtype)
        elif args.command == "preextract":
            preextract(cfg, checkpoint, digest, args.workers, args.limit, args.feature_dtype)
        else:
            train(cfg, checkpoint, digest, args)


if __name__ == "__main__":
    main()
