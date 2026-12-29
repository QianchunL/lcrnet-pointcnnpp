#!/usr/bin/env python3
"""Apply verified mini-training fixes to the upstream LCR-Net submodule checkout."""
import ast
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "LCR-Net"


def patch(relative, replacements):
    path = root / relative
    source = path.read_text(encoding="utf-8")
    updated = source
    for old, new in replacements:
        if new in updated:
            continue
        if updated.count(old) != 1:
            raise SystemExit(f"Expected source not found exactly once in {path}: {old[:80]}")
        updated = updated.replace(old, new, 1)
    ast.parse(updated, filename=str(path))
    if updated != source:
        path.write_text(updated, encoding="utf-8")
        print(f"Fixed: {path}")
    else:
        print(f"Already fixed: {path}")


patch(
    "experiments/registration/trainval_mixed.py",
    (
        ("cfg.train.lc_text_root = 'mixed'", "cfg.train.lc_text_root = '/mixed'"),
    ),
)

patch(
    "experiments/lcrnet/datasets/loop_closure/kitti/dataset.py",
    (
        ("seq_list = [5,6,7,9]", "seq_list = [5]"),
        (
            "        else :\n            datasets = []\n            for seq in seq_list:\n\n                dataset = []",
            "        elif mode == 'val':\n"
            "            datasets = []\n"
            "            for seq in seq_list:\n"
            "                datasets.extend(load_kitti_gt_pair_registration(txt_path, seq))\n"
            "            return datasets\n"
            "        else :\n            datasets = []\n            for seq in seq_list:\n\n                dataset = []",
        ),
    ),
)

path = root / "experiments/lcrnet/dataset_loop_closure.py"
source = path.read_text(encoding="utf-8")
updated = source
old_aug = "use_augmentation=cfg.train.use_augmentation,"
new_aug = "use_augmentation=cfg.train.use_augmentation if mode == 'train' else False,"
if old_aug in updated:
    updated = updated.replace(old_aug, new_aug, 1)
elif new_aug not in updated:
    raise SystemExit(f"Expected augmentation setting not found: {path}")
prefix = "    valid_loader = build_dataloader_stack_mode("
if updated.count(prefix) != 1:
    raise SystemExit(f"Expected one validation loader: {path}")
before, after = updated.split(prefix, 1)
if "shuffle=False," not in after.split("    return train_loader, valid_loader", 1)[0]:
    if "shuffle=True," not in after:
        raise SystemExit(f"Expected validation shuffle setting not found: {path}")
    after = after.replace("shuffle=True,", "shuffle=False,", 1)
updated = before + prefix + after
ast.parse(updated, filename=str(path))
if updated != source:
    path.write_text(updated, encoding="utf-8")
    print(f"Fixed: {path}")
else:
    print(f"Already fixed: {path}")

# Validate from epoch 5 onward so mini checkpoints can be selected early.
patch(
    "utils/engine/epoch_based_trainer.py",
    (("if self.epoch>30 and  self.epoch%5==0 :", "if self.epoch % 5 == 0:"),),
)

# Keep validation checkpoints and the final epoch; saving all 150 may fill the 50GB disk.
patch(
    "utils/engine/epoch_based_trainer.py",
    (("        self.save_snapshot(f'epoch-{self.epoch}.pth.tar')",
      "        if self.epoch % 5 == 0 or self.epoch == self.max_epoch:\n"
      "            self.save_snapshot(f'epoch-{self.epoch}.pth.tar')"),),
)

# The upstream threshold branch can return far more than the configured 256 matches.
# Cap correspondences before gathering dense patch features to avoid validation OOM.
patch(
    "experiments/lcrnet/modules/geotransformer/superpoint_matching.py",
    ((
        "            ref_corr_indices = corr[:, 0].long()\n"
        "            src_corr_indices = corr[:, 1].long()\n\n\n"
        "        return ref_corr_indices, src_corr_indices, corr_scores",
        "            top_scores, top_indices = corr_scores.topk(self.num_correspondences)\n"
        "            corr = corr[top_indices]\n"
        "            corr_scores = top_scores\n"
        "            ref_corr_indices = corr[:, 0].long()\n"
        "            src_corr_indices = corr[:, 1].long()\n\n\n"
        "        return ref_corr_indices, src_corr_indices, corr_scores",
    ),),
)

# Keep the original 150 epochs by default; allow a budgeted mini run from the shell.
patch(
    "experiments/registration/trainval_mixed.py",
    (
        ("import argparse\nimport time", "import argparse\nimport os\nimport time"),
        ("    cfg = make_cfg()\n    cfg.coarse_matching.num_correspondences = 256",
         "    cfg = make_cfg()\n    if os.environ.get('LCRNET_MAX_EPOCH'):\n"
         "        cfg.optim.max_epoch = int(os.environ['LCRNET_MAX_EPOCH'])\n"
         "    cfg.coarse_matching.num_correspondences = 256"),
    ),
)

# Validation uses evaluator metrics only: eval-mode forward omits the training-only mask.
path = root / "experiments/registration/trainval_mixed.py"
source = path.read_text(encoding="utf-8")
new_val = (
    "        result_dict = self.evaluator(output_dict, data_dict)\n"
    "        return output_dict, result_dict"
)
if new_val in source:
    print(f"Already fixed: {path}")
else:
    for old_loss in (
        "        loss_dict = self.loss_func(output_dict, data_dict)\n",
        "        loss_dict = self.loss_func(output_dict)\n",
    ):
        old_val = (
            old_loss
            + "        result_dict = self.evaluator(output_dict, data_dict)\n"
            + "        loss_dict.update(result_dict)\n"
            + "        return output_dict, loss_dict"
        )
        if old_val in source:
            patched = source.replace(old_val, new_val, 1)
            ast.parse(patched, filename=str(path))
            path.write_text(patched, encoding="utf-8")
            print(f"Fixed: {path}")
            break
    else:
        raise SystemExit(f"Expected validation code not found: {path}")
