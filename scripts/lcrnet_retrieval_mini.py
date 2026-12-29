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
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
LCR_ROOT = ROOT / "LCR-Net"
sys.path.insert(0, str(LCR_ROOT))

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


def feature_root(data_root, checkpoint_hash, feature_dtype):
    suffix = "fp16" if feature_dtype == "float16" else "fp32"
    return data_root / "feature(kpconv4)" / (checkpoint_hash[:12] + "-" + suffix)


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
    out_root = feature_root(data_root, checkpoint_hash, feature_dtype)
    manifest = out_root / "manifest.json"
    if manifest.exists():
        old = json.loads(manifest.read_text())
        if old.get("registration_sha256") != checkpoint_hash:
            raise RuntimeError(f"Feature manifest belongs to another checkpoint: {manifest}")

    dataset = OdometryKittiPairDataset(
        str(data_root), "all", seq=[2, 5], point_limit=None,
        use_augmentation=False, ground_segmentation=False, pre_load=False,
    )
    loader = make_loader(dataset, all_collate_fn_stack_mode, cfg, 1, workers, False)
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
                if shutil.disk_usage(data_root).free < 4 * 1024 ** 3:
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
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(details, indent=2) + "\n")
    print(json.dumps(details, indent=2))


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
        rng = np.random.default_rng() if self.augment else np.random.default_rng(7351 + anchor)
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


def train(cfg, checkpoint, checkpoint_hash, args):
    from experiments.lcrnet.model_family.LCRNet_GlobalDescrition import (
        TripletLoss,
        create_model as create_retrieval_model,
    )
    data_root = Path(cfg.data.dataset_root)
    features = feature_root(data_root, checkpoint_hash, args.feature_dtype)
    manifest = features / "manifest.json"
    if not manifest.is_file() or not json.loads(manifest.read_text()).get("complete"):
        raise RuntimeError(f"Complete feature extraction is required: {manifest}")
    feature_info = json.loads(manifest.read_text())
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
    cfg.train_mode = "half"
    model = create_retrieval_model(cfg).cuda()
    epoch = load_registration_encoder(model, checkpoint)
    for param in model.encoder.parameters():
        param.requires_grad_(False)
    optimizer = Adan(model.netvlad.parameters(), lr=cfg.optimadan.lr,
                     weight_decay=cfg.optimadan.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, cfg.optim.lr_decay_steps, gamma=cfg.optim.lr_decay)
    loss_fn = TripletLoss(cfg.triplet_loss.margin).cuda()
    run_name = "loop_detection_smoke" if args.smoke_batches else "loop_detection"
    if args.feature_dtype == "float32":
        run_name += "_fp32"
    out_dir = Path(cfg.output_root) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best = -1.0
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
    for current_epoch in range(1, args.epochs + 1):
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
            if args.smoke_batches and step >= args.smoke_batches:
                break
        scheduler.step()
        model.eval()
        val_losses = []
        ranks = []
        with torch.no_grad():
            for step, batch in enumerate(val_loader, 1):
                # The upstream model only emits triplets in its training branch.
                # Keep child modules in eval mode while selecting that branch.
                model.training = True
                try:
                    output = model(to_cuda(batch))
                finally:
                    model.training = False
                val_losses.append(loss_fn(output)["loss"].item())
                ranks.append(sampled_rank1(output))
                if args.smoke_batches and step >= args.smoke_batches:
                    break
        row = {
            "epoch": current_epoch,
            "train_loss": float(np.mean(train_losses)),
            "val_loss": float(np.mean(val_losses)),
            "val_sampled_rank1": float(np.mean(ranks)),
            "train_records": len(train_set),
            "val_records": len(val_set),
        }
        history.append(row)
        with open(out_dir / "metrics.csv", "w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        if row["val_sampled_rank1"] > best:
            best = row["val_sampled_rank1"]
            torch.save({"epoch": current_epoch, "model": model.state_dict(),
                        "registration_sha256": checkpoint_hash, "metrics": row},
                       out_dir / "best-val-sampled-rank1.pth.tar")
        print(json.dumps(row), flush=True)
    summary = {
        "selected_registration_checkpoint": str(checkpoint),
        "selected_registration_epoch": epoch,
        "registration_sha256": checkpoint_hash,
        "feature_manifest": str(manifest),
        "feature_dtype": args.feature_dtype,
        "train_sequence": 5,
        "validation_sequence": 2,
        "validation_metric": "sampled rank-1: nearest positive closer than nearest sampled negative",
        "validation_note": "Fixed 02 overlap records and candidate sampling; not full-sequence recall or paper AUC.",
        "best_retrieval_checkpoint": str(out_dir / "best-val-sampled-rank1.pth.tar"),
        "best_val_sampled_rank1": best,
        "epochs": args.epochs,
        "smoke_batches": args.smoke_batches,
        "config": {"batch_size": args.batch_size, "pos_num": args.pos_num,
                   "neg_num": args.neg_num, "seed": cfg.seed,
                   "neighbor_limits": NEIGHBOR_LIMITS},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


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
    args = parser.parse_args()
    cfg = make_cfg()
    cfg.data.dataset_root = str(args.data_root.resolve())
    if args.output_root is not None:
        cfg.output_root = str(args.output_root.resolve())
    if args.command == "prepare":
        prepare_annotations(args.data_root.resolve())
    else:
        checkpoint, digest = selected_checkpoint(args.checkpoint)
        if args.command == "preextract":
            preextract(cfg, checkpoint, digest, args.workers, args.limit, args.feature_dtype)
        else:
            train(cfg, checkpoint, digest, args)


if __name__ == "__main__":
    main()
