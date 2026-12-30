# 阶段一：原版 LCR-Net 跑通与 mini KITTI 验证

本阶段只使用 **原版 LCR-Net（KPConv 编码器）**。先用官方 `best-model-mixed.tar` 检查推理，再从头训练一个 mini KITTI 基线，确认配准和检索流程、损失及显存正常。PointCNN++ 的 mini 实验属于阶段二；两版模型的全量训练与正式评测属于阶段三。官方权重的输出不能当作自己训练的 baseline 成绩。

本文记录了 RTX 4090 上已完成的 05/02 mini 配准与检索探索训练。原仓库的路径和验证逻辑修正由总仓库脚本提供；命令默认从项目总仓库开始执行。

## 1. 开机前准备

- GitHub 总仓库已推送。mini 数据解压后约 14GB，可以先使用约 50GB 的现有系统盘；`/workspace` 当前位于 overlay 根盘，不是独立数据盘。
- 上传时压缩包与解压数据同时占空间；下采样、缓存和 checkpoint 还需要余量。在服务器运行 `df -h /workspace`、`findmnt -T /workspace`，并在解压后查看剩余空间。完整性核对成功后可移走服务器上的压缩包，保留 Mac 原件。空间不足时再扩容或挂载数据盘。
- 同一实例正常关机后系统盘会保留；删除或重装实例会清除系统盘。重要的代码、清单和训练权重应另存，全量阶段再按数据规模决定云存储容量。
- 本地的 `weights.zip` 已核对：约 225MB，包含 `best-model-lc.tar`、`best-model-ld.tar`、`best-model-mixed.tar`、`best-model-reg.tar`。阶段一先使用 `best-model-mixed.tar`。
- 取得 KITTI odometry 原始点云、相应位姿与标定。mini 训练建议选序列 05，验证选序列 02；若只下载部分帧，pair 标注也必须过滤到这些帧。
- 记下云平台提供的 SSH 登录命令和持久化存储的实际挂载路径。下文 `/data` 仅为示例。

## 2. 拉取代码、检查环境

阶段一暂时只初始化 LCR-Net 子模块，减少下载量。阶段二再初始化 Pointelligence 及其子模块。

```bash
git clone git@github.com:QianchunL/lcrnet-pointcnnpp.git
cd lcrnet-pointcnnpp
git submodule update --init LCR-Net
cd LCR-Net
git rev-parse HEAD
python --version
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
nvidia-smi
nvcc --version
```

已选的 `python310_torch260_cu124` 镜像应显示 Python 3.10、PyTorch 2.6.0 + cu124、RTX 4090，且能找到 `nvcc`。LCR-Net 上游主要在 PyTorch 2.4.1/CUDA 12.4/Python 3.8 下测试；当前组合需要通过编译和真实点云检查。LCR-Net 没有统一的 `requirements.txt`，先安装源码中直接用到的依赖：

```bash
apt-get update
apt-get install -y g++ ninja-build libegl1 libgl1 libglib2.0-0 libgomp1 libusb-1.0-0
python -m pip install numpy scipy open3d easydict einops faiss-cpu scikit-learn matplotlib tqdm tensorboard ipython ipdb
# 若出现 TensorBoard gencode 6.33.6 / protobuf runtime 6.31.1 版本错误：
python -m pip install --upgrade 'protobuf==6.33.6'
MAX_JOBS=4 python setup.py build develop
python -c "import torch; import utils.ext; print('LCR-Net extension OK')"
```

编译失败时保存完整日志，先核对 `nvcc`、驱动、PyTorch CUDA 版本和 C++ 编译器。保存 `python -m pip freeze`、`nvidia-smi`、代码提交哈希，供后续复现。

## 3. 官方权重推理检查

**不要把官方权重或 `weights.zip` 提交到普通 Git 仓库。** 从 Mac 使用平台给出的 SSH 地址/端口把压缩包上传到持久化存储，或使用平台文件上传功能；然后在服务器执行：

```bash
cd /path/to/lcrnet-pointcnnpp/LCR-Net
mkdir -p weights
unzip -j /path/to/persistent-storage/weights.zip best-model-mixed.tar -d weights
ls -lh weights/best-model-mixed.tar
```

官方 demo 自带几帧 `.npy`，不用先下载 KITTI。上游 `dataset_demo.py` 的 `__getitem__` 在未指定 `gt_text_root` 时使用了未赋值的局部变量 `dataset_root`。总仓库已提供可重复运行的修正脚本；从总仓库根目录执行，随后运行 demo：

```bash
cd /workspace/lcrnet-pointcnnpp
python scripts/fix_lcrnet_demo.py
cd LCR-Net
python demo/demo.py
```

脚本修正 demo 的 `dataset_root`，并将两个 THDRoFormer 模块中已废弃的 `np.int(feature_dim/2)` 改为 `feature_dim // 2`，以兼容新版 NumPy。脚本可重复运行；若上游文件与预期不同，它会报错并停止。运行后 LCR-Net 子模块会显示本地改动，这是预期现象。

检查是否打印 L2 描述子距离与 4×4 位姿矩阵，输出无 NaN/Inf。这里验证的是安装和官方模型推理，**不代表自己完成训练**。这处本地修正应提交到你的 LCR-Net fork 后再更新总仓库的子模块指针；在 fork 建立前，先保留修改记录。

## 4. mini KITTI 数据

原始 KITTI odometry 见 [官方数据页](https://www.cvlibs.net/datasets/kitti/eval_odometry.php)。当前 mini 选完整 05 序列训练、完整 02 序列验证；先保留这两条序列的全部 `.bin`，后续在配对清单中缩小样本，不要任意删除帧。你在 Mac 上整理的 `mini_dataset/` 结构已经正确：根目录下并列 `poses/` 与 `sequences/`，`sequences/02`、`sequences/05` 各有 `calib.txt`、`times.txt` 和 `velodyne/`。上传后直接把 `mini_dataset` 作为数据根目录，不需要再套一层 `dataset/`，也不需要给 `sequences` 改名。只传 `data_odometry_velodyne.zip` 不含位姿和标定。

假设上传后的标准数据根目录是 `KITTI_ROOT`，LCR-Net 当前源码还要求下面这些额外路径；`KITTI_ROOT` 必须改为服务器上的实际数据目录。

```text
KITTI_ROOT/
├── sequences/{05,02}/velodyne/000000.bin
├── sequences/{05,02}/calib.txt
├── poses/{05,02}.txt
├── calib/sequences/{05,02}/calib.txt                    # 给当前源码的兼容路径
├── semantic-kitti-labels/dataset/sequences/{05,02}/poses.txt  # 给当前源码的兼容路径
├── downsampled_xyzi/{05,02}/000000.npy
├── mixed/05.npz
├── mixed/02
└── overlap/overlap-based_gt_pairs/5_*.npz
```

在服务器解压后，从 LCR-Net 根目录运行下列命令，为源码建立兼容路径。若数据根目录已有同名文件，先检查内容，不要覆盖：

```bash
export KITTI_ROOT=/workspace/mini_dataset  # 若实际上传路径不同，在此改为真实路径
for seq in 02 05; do
  mkdir -p "$KITTI_ROOT/calib/sequences/$seq" "$KITTI_ROOT/semantic-kitti-labels/dataset/sequences/$seq"
  ln -s ../../../sequences/$seq/calib.txt "$KITTI_ROOT/calib/sequences/$seq/calib.txt"
  ln -s ../../../../poses/$seq.txt "$KITTI_ROOT/semantic-kitti-labels/dataset/sequences/$seq/poses.txt"
done
```

仓库 `LCR-Net/assets/data/kitti/` 提供配准标注。从 **LCR-Net 根目录**运行第 2 步，把训练 `.npz` 和验证文本 pair 清单放到数据根目录：

```bash
cd /workspace/lcrnet-pointcnnpp/LCR-Net
export KITTI_ROOT=/workspace/mini_dataset
mkdir -p "$KITTI_ROOT/mixed"
cp assets/data/kitti/registration/mixed/05.npz "$KITTI_ROOT/mixed/05.npz"
cp assets/data/kitti/registration/icp10/02 "$KITTI_ROOT/mixed/02"
ls -lh "$KITTI_ROOT/mixed/05.npz" "$KITTI_ROOT/mixed/02"
```

`mixed/02` 是**文本 pair 清单**，不能把 `.npz` 改名成文本。检索阶段还需把 `loop_detection/overlap/overlap-based_gt_pairs.zip` 解压到 `KITTI_ROOT/overlap/`。

若进一步只保留部分帧，必须同时过滤训练配对、验证配对和检索正负例，确保每个引用的帧号都有点云。首轮先用完整 05、02 序列更省数据适配工作。原版和 PointCNN++ 版沿用相同 mini 清单；不要使用验证序列调整训练样本。

先核查上传结果：

```bash
for seq in 02 05; do
  test -s "$KITTI_ROOT/poses/$seq.txt" || echo "missing pose: $seq"
  test -s "$KITTI_ROOT/sequences/$seq/calib.txt" || echo "missing calib: $seq"
  test -s "$KITTI_ROOT/sequences/$seq/velodyne/000000.bin" || echo "missing first scan: $seq"
  printf '%s: ' "$seq"
  find "$KITTI_ROOT/sequences/$seq/velodyne" -maxdepth 1 -name '*.bin' | wc -l
  wc -l < "$KITTI_ROOT/poses/$seq.txt"
done
df -h "$KITTI_ROOT"
```

每条序列的 `.bin` 数与位姿行数应对应；若只上传了部分帧，则按配对清单核对每个所需帧号。上面 `find` 的数字与 `wc -l` 输出顺序分别是点云帧数、位姿数。

第 3 步从**总仓库根目录**运行路径配置脚本。它会设置 `config_model.py` 的数据与输出路径，并同步修正 `config_reg.py` 的初始化输出路径；无需在服务器手动编辑源码：

```bash
cd /workspace/lcrnet-pointcnnpp
python scripts/configure_lcrnet_mini.py
```

默认数据根目录为 `/workspace/mini_dataset`，输出根目录为 `/workspace/lcrnet-output/stage1-baseline`。若以后改用独立数据盘，可用 `--data-root`、`--output-root` 指定新路径。脚本会先检查 02、05 的基础文件；重复执行相同命令是安全的。

然后执行真实存在的下采样脚本：

```bash
python data/Kitti/downsample_pcd.py
```

该脚本遍历 00–10，未下载的序列会跳过。抽查训练和验证 pair：两端 `downsampled_xyzi/<序列>/<六位帧号>.npy` 均存在、形状为 `N×4`、数值有限，位姿与标定覆盖对应帧号。保存 mini 清单及其数量，阶段二沿用同一清单。

## 5. 从头训练原版 mini 基线

这是**新的训练**：不要传入官方 `best-model-mixed.tar` 作为训练结果。当前源码直接运行前须做以下最小修正。总仓库提供了可重复运行的脚本；在总仓库根目录执行：

```bash
cd /workspace/lcrnet-pointcnnpp
git pull --ff-only
python scripts/fix_lcrnet_mini_training.py
```

脚本修正以下问题：

1. 训练使用序列 05，验证使用序列 02；训练清单路径改为 `/mixed`。
2. 验证配对改用已有的 `load_kitti_gt_pair_registration` 读取 12 个变换数，避免缺少 `transform`。
3. 评估模式不提供训练用的 `mask`，因此验证只计算 `RR/RRE/RTE` 等配准指标；训练 loss 仍用于观察优化过程。
4. 验证关闭随机点云增强与 DataLoader shuffle，使固定的 02 配对可重复评测。
5. 修正验证匹配器：超过阈值的对应关系按分数截断到配置的 256 个，避免匹配头突然申请数十 GB 显存。
6. mini 阶段从第 5 轮起每 5 轮验证，只保留验证轮次和最后一轮的 checkpoint，减少 50GB 系统盘占用。

mini 试运行的 epoch 与验证频率仍需按实际训练时长设定；默认配准训练 150 epoch，且第 30 轮以后每 5 轮才验证。记录这些临时设置，不能把 mini 指标当成正式结果。

准备好 `mixed/05.npz` 与文本 `mixed/02` 后，先从总仓库根目录运行限量的前向、反向与验证计时（默认训练 20 批、验证 10 批，输出单独放在 `stage1-smoke`）：

```bash
cd /workspace/lcrnet-pointcnnpp
python scripts/run_lcrnet_mini_smoke.py
```

确认 loss 有限、显存与耗时可接受后，再从 LCR-Net 根目录运行正式 mini 训练。原版默认 150 epoch；20 批短测约 38.5 秒，按 808 批/轮粗算仅训练就约 26 分钟/轮，150 轮约 65 小时，尚未计入验证。先用相同预算为原版与改进版做 10 轮探索，不要直接启动 150 轮：

```bash
cd /workspace/lcrnet-pointcnnpp/LCR-Net
LCRNET_MAX_EPOCH=10 python experiments/registration/trainval_mixed.py
```

训练器自动将 `train/loss` 等训练指标，以及 `val/RR`、`val/RRE`、`val/RTE` 写入 TensorBoard；第 5、10 轮验证后保存对应 checkpoint。跑完从总仓库目录导出曲线、CSV 和最佳权重：

```bash
cd /workspace/lcrnet-pointcnnpp
python scripts/summarize_lcrnet_mini.py
```

输出位于 `/workspace/lcrnet-output/stage1-baseline/registration/`：`loss_curves.png`、`validation_curves.png`、`train_metrics.csv`、`validation_metrics.csv`、`best_checkpoint.json`、`best-val-RR.pth.tar`。选择规则是 **02 验证 RR 最高**，平局依次取 RTE、RRE 更低者；RR 使用当前配置的 RRE < 5° 且 RTE < 2m。保存实验使用的代码提交、补丁、配置、随机种子和日志。相同 02 配对与训练预算下比较原版和 PointCNN++，不要用训练 loss 选最佳权重。

检查训练 loss 有限且有下降趋势、验证 RR/RRE/RTE 有效、保存的 `epoch-*.pth.tar`，并记录真实点云前向/反向的峰值显存。当前训练器不会自动产生名为 `best-model-*.tar` 的文件；从验证结果手动选权重并记录 epoch。

### 检索训练与 mini 评测

检索使用本次配准 mini 训练选出的第 10 轮权重。上游预提取脚本导入了不存在的初始化类、写死权重路径；上游检索训练的验证步骤为空，而且直接用配准训练的 `--snapshot` 会错误地尝试恢复另一模型的优化器。总仓库的 `scripts/lcrnet_retrieval_mini.py` 提供独立入口，不修改子模块源码。它严格加载配准 checkpoint 的 `encoder.*` 参数，只训练 NetVLAD 头，输出文件放在所选配准权重 SHA-256 对应的特征目录。特征以 FP16 缓存在磁盘、训练时转为 FP32；这是 mini 阶段为适应 50GB 系统盘所做的存储折中，应在原版与 PointCNN++ 对照中保持一致。

首次运行时，先从子模块自带 zip 解出 02/05 标注，再用少量帧检查预提取及磁盘占用。服务器已完成 02 的 4661 帧与 05 的 2761 帧 FP16 特征提取，manifest 为 `complete: true`；实际占用以 `du -sh` 为准。脚本在剩余空间低于 4GiB 时停止。正式全量训练的磁盘安排见[存储规划与迁移](存储规划与迁移_README.md)。首次准备命令从总仓库根目录运行：

```bash
cd /workspace/lcrnet-pointcnnpp
git pull --ff-only
REG_CKPT=/workspace/lcrnet-output/stage1-baseline/registration/best-val-RR.pth.tar
python scripts/lcrnet_retrieval_mini.py prepare
python scripts/lcrnet_retrieval_mini.py preextract --checkpoint "$REG_CKPT" --limit 2
python scripts/lcrnet_retrieval_mini.py preextract --checkpoint "$REG_CKPT"
python -m pip install pytorch-metric-learning
python scripts/lcrnet_retrieval_mini.py train --checkpoint "$REG_CKPT" --epochs 1 --smoke-batches 2 --run-name retrieval-check
```

`preextract --limit 2` 会标记不完整；完整提取结束后 manifest 才标记 `complete: true`，训练才会启动。已完成的两批短测训练/验证 loss 有限，但仅两条验证记录的 rank-1 不能当作正式结果。

当前脚本按轮写 `epoch_seconds` 与预计剩余时间，每 250 批打印进度；每轮原子保存 `last.pth.tar`（模型、Adan 优化器、调度器、随机状态、历史）和最佳验证模型。用独立目录重新从配准权重开始，保留先前不可续训的 `loop_detection/` 一轮探索结果：

```bash
python scripts/lcrnet_retrieval_mini.py train --checkpoint "$REG_CKPT" --epochs 10 --run-name loop_detection_resumable
```

如果只运行几轮后暂停，可在首次命令末尾加 `--max-epochs-this-run 3`，让它在完整的第 3 轮结束后自行退出。以后从相同目录恢复，目标仍是总计 10 轮：

```bash
python scripts/lcrnet_retrieval_mini.py train --checkpoint "$REG_CKPT" --epochs 10 --run-name loop_detection_resumable --resume
```

只有该脚本写出的 `last.pth.tar` 才支持完整续训；旧 `loop_detection/` 目录只有最佳模型，没有优化器状态，不能作为严格续训起点。新产物在 `/workspace/lcrnet-output/stage1-baseline/loop_detection_resumable/`：`metrics.csv`、`summary.json`、`last.pth.tar` 和 `best-val-sampled-rank1.pth.tar`。验证从 02 的 overlap 标注对锚帧固定采样正负候选，报告 triplet loss 与采样候选 rank-1。这个指标只用于 mini 调试与选权重，不是完整序列 Recall@1 或论文 AUC。检索正负候选仅来自各自同一序列；05 用于训练，02 仅用于选权重。

记录 `git rev-parse HEAD`、子模块提交、`python -m pip freeze`、`nvidia-smi`、运行命令和日志；保留配准与检索的 JSON、CSV、曲线及所选 checkpoint。配准 mini 评测若需逐对成功/失败与估计位姿，仍需另做导出，不能从当前汇总 CSV 还原。


### 已完成的原版 mini 结果（2026-12-30）

| 模块 | 训练 / 验证 | 最佳轮次与选权重规则 | 指标 |
| --- | --- | --- | --- |
| 配准 | 05：808 个训练锚帧；02：478 个固定验证配对 | 第 10 轮；验证 RR 最高 | RR 0.991632、RRE 0.180671°、RTE 0.113774m；训练 loss 第 1→10 轮为 6.099→3.770 |
| 检索 | 05：2700 条可用 overlap 训练记录；02：4450 条可用验证记录 | 第 10 轮；采样 rank-1 最高，平局取验证 loss 低者 | 采样 rank-1 0.995955、验证 triplet loss 0.498013；训练 loss 第 1→10 轮为 0.546901→0.091089 |

检索使用所选配准 checkpoint 的 KPConv 编码器；特征 FP16 落盘、训练读入 FP32，固定采样 3 个正例和 3 个负例，种子 7351。运行时总仓库提交为 `6d707a3c4e56a66387f73b6dc6e04b1f6e943ffd`，LCR-Net 子模块提交为 `b1d2263bdd7fcbbd96e59b9dbf4f74895675878d`，且子模块有预期的本地修正。02 是选权重验证集，不是独立测试集；检索采样 rank-1 不是完整序列 Recall@1 或论文 AUC。

从总仓库根目录运行汇总脚本，校验逐轮 CSV 与最佳权重轮次，生成检索曲线、最佳权重摘要、代码补丁与环境记录：

```bash
cd /workspace/lcrnet-pointcnnpp
git pull --ff-only
python scripts/summarize_lcrnet_retrieval_mini.py \
  --training-commit 6d707a3c4e56a66387f73b6dc6e04b1f6e943ffd \
  --log-file /workspace/lcrnet-output/stage1-baseline/retrieval-resumable.log
```

检索汇总脚本已在服务器运行：最佳轮次 10，所选 checkpoint SHA-256 为 `4a9e675cfe6cd4d11be6da6a96026755a343bc9caf142f04965df1c251c80f9a`；10 轮训练与验证共 4.291 小时。产物在 `loop_detection_resumable/`：`retrieval_curves.png`、`retrieval_best.json`、`metrics.csv`、`summary.json`、`best-val-sampled-rank1.pth.tar` 和 `provenance/`（代码补丁、配置、环境与日志）。

配准已用所选第 10 轮 checkpoint 完整重跑固定的 478 对 02 验证配对，逐对保存估计/真值变换、RRE/RTE、成功标记及俯视样例图。最终复核固定 seed 7351、关闭增强，并使用原训练日志记录的邻居上限 `[53, 60, 68, 74]`；其结果与此前 seeded 校准复核一致：**474/478 成功，RR 0.991632、平均 RRE 0.175096°、平均 RTE 0.112932m**。训练时的 TensorBoard 汇总为 RR 0.991632、RRE 0.180671°、RTE 0.113774m；因此上表保留训练时选权重依据，逐对复核值单独报告，不把两者混写。最初未固定 seed 的导出得到 473/478 成功，作为排查运行设置的记录保留，不作为最终逐对复核值。

逐对复核产物在 `registration/recheck-fixed-neighbors/`：`registration_pairs.csv`、`registration_transforms.npz`、`pair_export_summary.json`、`registration_examples.png`。样例图包括成功配对 2584→2594 与失败配对 1848→1855。所选配准 checkpoint SHA-256 为 `9c3ae39dbfe839ebef64617ba4e5b5dc7e999c6f62a76ef0a7a5a8604722ae1e`。重跑命令：

```bash
python scripts/export_lcrnet_registration_mini_pairs.py \
  --run-dir /workspace/lcrnet-output/stage1-baseline/registration/recheck-fixed-neighbors-new \
  --neighbor-limits 53 60 68 74
```

阶段一的**原版 mini baseline**至此完成训练、验证、权重选择、逐轮指标与必要样例记录。两项 02 指标均来自验证集；正式全量训练和独立测试仍属于后续阶段。第二阶段可先在现有磁盘上做 PointCNN++ 编译、单帧算子前向/反向和少量真实配对短测；这类短测不生成全序列特征缓存。开始第二阶段完整特征预提取或长期 mini 训练前，应核对实际剩余空间与预计产物体积；空间不足时按[存储规划与迁移](存储规划与迁移_README.md)迁移。第三阶段全量数据与两版缓存放持久化数据盘。

## 6. 可视化检查

可视化是检查手段，不是数据准备或训练的前置条件。

- **Open3D：**建议在有桌面环境的 Mac 上抽查 02、05 各一帧点云，后续再看配准前后点云。KITTI `.bin` 不是 Open3D 可直接读取的通用点云文件；先用 `numpy.fromfile(path, dtype=np.float32).reshape(-1, 4)` 读取，再将前三列交给 `open3d.geometry.PointCloud`。服务器无图形桌面时不要直接运行 `draw_geometries`。参考 [Open3D 可视化文档](https://www.open3d.org/docs/release/tutorial/visualization/visualization.html)。
- **TensorBoard：**训练时查看训练 loss 和验证 RR/RRE/RTE。输出根目录按上文 `config_model.py` 中的 `_C.output_root` 设置；确认事件文件产生后运行 `tensorboard --logdir /实际输出根目录/registration/snapshots/events --host 127.0.0.1 --port 6006`，再通过平台端口映射或 SSH 转发访问。若目录中没有事件文件，先检查训练日志与写入逻辑。参考 [PyTorch TensorBoard 文档](https://docs.pytorch.org/tutorials/recipes/recipes/tensorboard_with_pytorch.html)。

## 7. 本阶段完成条件与下一步

- 官方 `best-model-mixed.tar` 的 demo 推理成功，能输出描述子距离和位姿。
- 原版 mini 配准从头训练可更新参数、损失有限且有下降趋势；验证样本与训练样本独立。
- 原版 mini 检索已完成 10 轮训练和 02 验证；保存所选权重、逐轮指标与曲线。
- 已保存代码提交哈希、环境版本、mini 配对数量、配置、日志和所选权重；峰值显存若未在运行日志中记录，应在后续相同配置短测中补充。

下一阶段在**相同 mini 清单**上接入 PointCNN++。最后才按统一训练/验证/测试划分，分别从头训练原版和改进版并做全量评测。详细的全量实验设计保留在 [完整实验方案](LCR-Net_PointCNN++完整实验方案.md)。
