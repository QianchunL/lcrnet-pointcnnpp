#!/usr/bin/env python3
"""Recheck B0/P1 on identical 02 inputs, export paired results and P1 curves."""
import argparse
import csv
import hashlib
import json
import math
import pickle
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "LCR-Net"), str(ROOT / "pointelligence")]


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def metrics_summary(rows, prefix):
    success = np.array([r[prefix + "_success"] for r in rows], dtype=bool)
    result = {"pairs": len(rows), "successes": int(success.sum()), "RR": float(success.mean())}
    for name in ("RRE_deg", "RTE_m"):
        values = np.array([r[prefix + "_" + name] for r in rows])
        result[name] = {"all_mean": float(values.mean()), "all_median": float(np.median(values)),
                        "all_p95": float(np.percentile(values, 95)),
                        "success_mean": float(values[success].mean()) if success.any() else None}
    return result


def prepare_output(output, diagnostic=False):
    """Allow a completed smoke child, but never overwrite a full-run artifact."""
    if diagnostic:
        output.mkdir(parents=True, exist_ok=False)
        return
    if output.exists():
        if not output.is_dir() or any(
                child.name != "smoke" or not child.is_dir() or child.is_symlink()
                for child in output.iterdir()):
            raise FileExistsError(f"Full recheck output already contains artifacts: {output}")
    else:
        output.mkdir(parents=True, exist_ok=False)
    # Exclusive reservation also prevents two full runs starting in the same parent.
    with (output / ".full-run-started").open("x") as stream:
        stream.write("Full recheck reserved; use a fresh --output path to repeat.\\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/workspace/mini_dataset"))
    parser.add_argument("--p1-run", type=Path, default=Path("/workspace/lcrnet-output/stage2-pointcnnpp/registration"))
    parser.add_argument("--b0-checkpoint", type=Path, default=Path("/workspace/lcrnet-output/stage1-baseline/registration/best-val-RR.pth.tar"))
    parser.add_argument("--output", type=Path, default=Path("/workspace/lcrnet-output/stage2-pointcnnpp/registration/paired-recheck"))
    parser.add_argument("--limit", type=int, default=0, help="Diagnostic prefix, automatically writes under smoke/")
    args = parser.parse_args()
    if args.limit < 0 or args.limit > 478:
        parser.error("limit must be in [0,478]")
    output = args.output.resolve()
    if args.limit:
        output = output / "smoke"
    # Never overwrite a previous recheck or training files.
    prepare_output(output, diagnostic=bool(args.limit))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from experiments.lcrnet.config_reg import make_cfg
    from experiments.lcrnet.data import registration_collate_fn_stack_mode
    from experiments.lcrnet.datasets.loop_closure.kitti.dataset import OdometryKittiDataset
    from experiments.lcrnet.model_family.LCRNet_Matching import create_model
    from experiments.lcrnet.loss_reg import Evaluator
    from utils.utils.torch import to_cuda

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    cfg = make_cfg()
    cfg.data.dataset_root = str(args.data_root.resolve())
    cfg.neighbor_limits = [53, 60, 68, 74]
    cfg.coarse_matching.num_correspondences = 256
    dataset = OdometryKittiDataset(cfg.data.dataset_root, "/mixed", "val", seq=[2],
                                  point_limit=30000, use_augmentation=False,
                                  ground_segmentation=cfg.train.ground_segmentation)
    if len(dataset) != 478 or "transform" not in dataset.metadata[0]:
        raise RuntimeError("Expected 478 fixed validation pairs with transforms")
    paths = {"b0": args.b0_checkpoint.resolve(),
             "p1": (args.p1_run / "best-val-RR.pth.tar").resolve()}
    models, weights = {}, {}
    for name in ("b0", "p1"):
        snapshot = torch.load(paths[name], map_location="cpu", weights_only=False)
        if name == "p1":
            config = snapshot["config"]
            if config.get("smoke_batches") or config["train_sequence"] != 5 or config["val_sequence"] != 2:
                raise RuntimeError("P1 checkpoint is not a full mini 05/02 selection")
            if config["neighbor_limits"] != cfg.neighbor_limits:
                raise RuntimeError("P1 neighbor configuration differs from recheck")
            if config["point_limit"] != 30000 or config["train_augmentation"]["ground_segmentation"] != cfg.train.ground_segmentation:
                raise RuntimeError("P1 preprocessing configuration differs")
            if config["validation"]["rre_threshold"] != cfg.eval.rre_threshold or config["validation"]["rte_threshold"] != cfg.eval.rte_threshold:
                raise RuntimeError("P1 registration thresholds differ")
            cfg.backbone.backbone_type = "pointcnnpp"
            opts = {k: v for k, v in config["encoder"].items()
                    if k in ("radii", "cross_radii", "widths", "blocks")}
            opts["debug"] = False
            cfg.backbone.pointcnnpp = opts
        else:
            cfg.backbone.backbone_type = "kpconv"
        model = create_model(cfg).cuda().eval()
        model.load_state_dict(snapshot["model"], strict=True)
        models[name] = model
        weights[name] = {"path": str(paths[name]), "sha256": sha256(paths[name]),
                         "epoch": int(snapshot["epoch"])}
        del snapshot
    evaluator = Evaluator(cfg).cuda()
    protocol = {"sequence": 2, "pairs": len(dataset), "point_limit": 30000,
                "neighbor_limits": cfg.neighbor_limits, "augmentation": False,
                "pair_seed": "7351 + 100000 + pair_index",
                "sampling": "one CPU sample and one pyramid shared by both models",
                "metadata_sha256": hashlib.sha256(pickle.dumps(dataset.metadata, protocol=4)).hexdigest(),
                "rre_threshold_deg": cfg.eval.rre_threshold, "rte_threshold_m": cfg.eval.rte_threshold,
                "torch": torch.__version__, "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0)}
    (output / "protocol.json").write_text(json.dumps({"protocol": protocol, "weights": weights}, indent=2) + "\n")
    rows, transforms = [], {"gt": [], "b0": [], "p1": []}
    count = args.limit or len(dataset)
    csv_path = output / "paired_results.csv"
    with csv_path.open("x", newline="") as stream, torch.no_grad():
        writer = None
        for index in range(count):
            pair_seed = 7351 + 100000 + index
            seed_all(pair_seed)
            sample = dataset[index]
            if int(sample["seq_id"]) != 2:
                raise RuntimeError("Non-02 validation sample")
            point_digest = hashlib.sha256()
            for key in ("ref_points", "src_points", "transform"):
                point_digest.update(np.ascontiguousarray(sample[key]).tobytes())
            batch = registration_collate_fn_stack_mode(
                [sample], cfg.backbone.num_stages, cfg.backbone.init_voxel_size,
                cfg.backbone.init_radius, cfg.neighbor_limits, precompute_data=True)
            data = to_cuda(batch)
            row = {"pair_index": index, "seq_id": 2,
                   "anchor_idx": int(sample["anc_idx"]), "positive_idx": int(sample["pos_idx"]),
                   "input_sha256": point_digest.hexdigest()}
            transforms["gt"].append(data["transform"].detach().cpu().numpy())
            for name, model in models.items():
                seed_all(pair_seed)
                prediction = model(data)
                result = evaluator(prediction, data)
                for metric, target in (("RR", "success"), ("RRE", "RRE_deg"), ("RTE", "RTE_m"),
                                       ("PIR", "PIR"), ("IR", "IR")):
                    value = float(result[metric])
                    empty = metric in ("PIR", "IR") and math.isnan(value)
                    if empty:
                        value = 0.
                    if not math.isfinite(value):
                        raise RuntimeError(f"Nonfinite metric {metric}, {name}, pair {index}")
                    row[name + "_" + target] = int(value) if metric == "RR" else value
                    if metric in ("PIR", "IR"):
                        row[name + "_empty_" + metric] = int(empty)
                transforms[name].append(prediction["estimated_transform"].detach().cpu().numpy())
                del prediction, result
            row["outcome"] = ("both_success" if row["b0_success"] and row["p1_success"] else
                              "p1_only" if row["p1_success"] else
                              "b0_only" if row["b0_success"] else "both_failed")
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            rows.append(row)
            del data, batch, sample
            if (index + 1) % 50 == 0:
                print(json.dumps({"pair": index + 1, "pairs": count}), flush=True)
    np.savez_compressed(output / "paired_transforms.npz",
                        **{k: np.stack(v) for k, v in transforms.items()})
    counts = {key: sum(r["outcome"] == key for r in rows)
              for key in ("both_success", "p1_only", "b0_only", "both_failed")}
    report = {"complete": count == 478, "diagnostic_limit": args.limit,
              "protocol": protocol, "weights": weights, "outcomes": counts,
              "b0": metrics_summary(rows, "b0"), "p1": metrics_summary(rows, "p1"),
              "note": "02 selects checkpoints; not independent testing. Recheck pair-seeding differs from original training validation; report separately."}
    (output / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (output / "comparison.md").write_text(
        "# Mini registration paired recheck\n\n"
        "| Model | Epoch | Successes | RR | All-pair RTE (m) | All-pair RRE (deg) |\n"
        "| --- | --- | --- | --- | --- | --- |\n" +
        "\n".join(f"| {name.upper()} | {weights[name]['epoch']} | {report[name]['successes']}/{count} | "
                  f"{report[name]['RR']:.6f} | {report[name]['RTE_m']['all_mean']:.6f} | "
                  f"{report[name]['RRE_deg']['all_mean']:.6f} |" for name in ("b0", "p1")) +
        "\n\n" + report["note"] + "\n")

    # Representative examples: changed outcomes first, then common failure/success.
    selected = []
    for outcome in ("p1_only", "b0_only", "both_failed", "both_success"):
        candidates = [i for i, r in enumerate(rows) if r["outcome"] == outcome]
        if candidates:
            candidates.sort(key=lambda i: rows[i]["p1_RTE_m"])
            selected.append(candidates[len(candidates) // 2])
    fig, axes = plt.subplots(len(selected), 3, figsize=(15, 4 * len(selected)), squeeze=False)
    rng = np.random.default_rng(7351)
    for panel, index in enumerate(selected):
        row = rows[index]
        clouds = []
        for frame in (row["positive_idx"], row["anchor_idx"]):
            points = np.load(args.data_root / "downsampled_xyzi/02" / f"{frame:06d}.npy")[:, :3]
            if len(points) > 2000:
                points = points[rng.choice(len(points), 2000, replace=False)]
            clouds.append(points)
        ref, src = clouds
        for col, name in enumerate(("before", "b0", "p1")):
            aligned = src
            if name != "before":
                transform = transforms[name][index]
                aligned = src @ transform[:3, :3].T + transform[:3, 3]
            ax = axes[panel, col]
            ax.scatter(ref[:, 0], ref[:, 1], s=1, alpha=0.4)
            ax.scatter(aligned[:, 0], aligned[:, 1], s=1, alpha=0.4)
            title = f"{row['anchor_idx']} -> {row['positive_idx']}: {row['outcome']} / {name}"
            if name != "before":
                title += f"\nRTE={row[name + '_RTE_m']:.3f}m, RRE={row[name + '_RRE_deg']:.3f}deg"
            ax.set_title(title)
            ax.set_aspect("equal", adjustable="box")
            ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "paired_examples.png", dpi=150)
    plt.close(fig)

    # Training reports are copied for provenance; original training files stay untouched.
    history_file = args.p1_run / "metrics.csv"
    if history_file.is_file():
        with history_file.open() as stream:
            history = list(csv.DictReader(stream))
        epochs = [int(r["epoch"]) for r in history]
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        axes[0, 0].plot(epochs, [float(r["train_loss"]) for r in history], marker="o")
        axes[0, 0].set_title("P1 train loss")
        validated = [r for r in history if int(r["val_pairs"]) > 0]
        axes[0, 1].plot([int(r["epoch"]) for r in validated],
                        [float(r["val_RR"]) for r in validated], marker="o")
        axes[0, 1].set_title("P1 original validation RR (selection)")
        for key in ("train_peak_allocated_gib", "train_peak_reserved_gib"):
            axes[1, 0].plot(epochs, [float(r[key]) for r in history], label=key)
        axes[1, 0].set_title("P1 training peak memory (GiB)")
        axes[1, 0].legend(fontsize=7)
        axes[1, 1].plot(epochs, [float(r["train_seconds"]) for r in history], marker="o")
        axes[1, 1].set_title("P1 training seconds / epoch")
        for ax in axes.flat:
            ax.set_xlabel("Epoch")
            ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(output / "p1_training_curves.png", dpi=150)
        plt.close(fig)
        (output / "p1_metrics.csv").write_bytes(history_file.read_bytes())
    for name in ("summary.json", "config.json"):
        path = args.p1_run / name
        if path.is_file():
            (output / ("p1_" + name)).write_bytes(path.read_bytes())
    manifest = {"weights": weights, "files": {p.name: sha256(p) for p in sorted(output.iterdir()) if p.is_file()}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
