# 阶段一：LCR-Net 基线复现

本阶段先运行原始 KPConv 编码器的 LCR-Net，获得后续 PointCNN++ 实验的对照。顺序是：**环境与官方权重推理 → mini KITTI 数据闭环 → 全量 KITTI 训练与评测**。mini 结果用于检查流程和收敛，全量结果用于论文主表。当前仓库尚未在租用的 RTX 4090 上运行；下文的“验收”是待执行的检查，不是已完成的实验结果。

本文以本地 `LCR-Net/` 源码为准。所有命令都在该目录执行。命令中的 `/data/kitti`、`/data/lcrnet-output/baseline` 是示例路径，须替换为云服务器实际挂载点。代码、数据、输出分开存放；数据和检查点不要放进只有 50 GB 的系统盘。

## 0. 先固定实验协议

不要直接把仓库现有的默认序列划分当作论文主实验。当前配准混合训练代码使用 `[05, 06, 07, 09]`，检索训练使用 `[03, 04, 05, 06, 07, 08, 09]`，其中 `09` 或 `08` 又出现在连续配准测试中。阶段一正式对照建议统一为下表，并在改动源码后记录提交哈希：

| 用途 | KITTI 序列 | 说明 |
| --- | --- | --- |
| 训练 | 01、03–07 | 配准与检索用同一训练序列池；具体 pair 清单分别固定。 |
| 验证 | 02 | 只用于选参数与选权重。 |
| 测试 | 00、08–10 | 00 做回环检索及闭环配准；08–10 做连续配准。 |

mini 阶段可只取训练序列 05 的部分样本和验证序列 02 的部分样本，先不下载全部序列。mini 训练/验证清单须保存，且验证帧不进入训练。正式阶段使用完整清单。如果为了尽快检查原始源码而暂时保留其默认拆分，结果应标成“源码调通实验”，不能作为最终无泄漏对照。

## 1. 服务器环境与代码

建议使用已选的 `python310_torch260_cu124` 镜像。镜像名称只能证明预装包版本；先在实例内确认系统、驱动和 CUDA 编译器：

```bash
cd /path/to/LCR-Net
git rev-parse HEAD
python --version
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
nvidia-smi
nvcc --version
```

预期是 Python 3.10、PyTorch 2.6.0 + cu124、RTX 4090 可见，且 `nvcc` 可执行。LCR-Net README 已测试到 PyTorch 2.4.1/CUDA 12.4/Python 3.8；本项目的 2.6.0/Python 3.10 组合还需要通过下面的扩展编译和真实数据检查。

原仓库没有统一的 `requirements.txt`。按实际导入先安装常用依赖，并在安装日志中锁定最终版本：

```bash
python -m pip install numpy scipy open3d easydict einops faiss-cpu scikit-learn matplotlib tqdm tensorboard ipython
MAX_JOBS=4 python setup.py build develop
python -c "import utils.ext; print('LCR-Net extension OK')"
```

若扩展编译失败，先检查 `nvcc --version`、`torch.version.cuda`、GCC 版本与编译日志；不要只以 `torch.cuda.is_available()` 为安装成功依据。安装依赖后保存 `python -m pip freeze` 与 `git rev-parse HEAD` 的输出。

## 2. 数据准备

### 2.1 目录与来源

原始 KITTI odometry 点云从 [KITTI odometry 页面](https://www.cvlibs.net/datasets/kitti/eval_odometry.php)取得。配准与检索代码还读取位姿、标定、下采样点云及任务标注。目标目录至少如下：

```text
/data/kitti/
├── sequences/05/velodyne/000000.bin
├── sequences/02/velodyne/000000.bin
├── calib/sequences/05/calib.txt
├── calib/sequences/02/calib.txt
├── semantic-kitti-labels/dataset/sequences/05/poses.txt
├── semantic-kitti-labels/dataset/sequences/02/poses.txt
├── downsampled_xyzi/05/000000.npy
├── downsampled_xyzi/02/000000.npy
├── mixed/05.npz
├── mixed/02
├── icp10/08
├── loop_overlap0.3/00
└── overlap/
    ├── overlap-based_gt_pairs/5_*.npz
    └── loop_gt_seq00_0.3overlap_inactive.npz
```

`sequences`、`calib`、`semantic-kitti-labels` 的相对路径来自当前源码，不要只下载 `.bin`。mini 阶段仅需所选序列及相应标注；正式阶段再补齐 01、03–07、02、00、08–10。检索评测要有连续的帧序号与完整描述子，不能从序列中任意抽散帧后直接运行原评测器。

仓库提供部分标注：`assets/data/kitti/registration/{mixed,icp10,loop_distance4,loop_overlap0.3}` 与 `assets/data/kitti/loop_detection/overlap`。例如：

```bash
export KITTI_ROOT=/data/kitti
mkdir -p "$KITTI_ROOT"/{mixed,icp10,loop_distance4,loop_overlap0.3,overlap}
cp -a assets/data/kitti/registration/mixed/. "$KITTI_ROOT/mixed/"
cp -a assets/data/kitti/registration/icp10/. "$KITTI_ROOT/icp10/"
cp -a assets/data/kitti/registration/loop_distance4/. "$KITTI_ROOT/loop_distance4/"
cp -a assets/data/kitti/registration/loop_overlap0.3/. "$KITTI_ROOT/loop_overlap0.3/"
cp -a assets/data/kitti/loop_detection/overlap/loop_gt_seq00_0.3overlap_inactive.npz "$KITTI_ROOT/overlap/"
unzip assets/data/kitti/loop_detection/overlap/overlap-based_gt_pairs.zip -d "$KITTI_ROOT/overlap/"
```

解压后的目录应为 `overlap/overlap-based_gt_pairs/`。复制前核对标注所引用的帧是否已经下载。仓库提供的 `mixed/*.npz` 适用于训练，但当前验证加载器还会按文本格式读取 `mixed/02`。可从 `icp10/02` 选取验证 pair，过滤到已下载的帧后写为 `mixed/02`；也可调整加载器单独读取验证路径。不要把 `.npz` 改名成文本文件。mini 训练用的 `mixed/05.npz` 和检索样本也需过滤到实际存在的帧，不能只截取点云而保留指向缺失帧的完整标注。

### 2.2 点云下采样与数据校验

在 `experiments/lcrnet/config_model.py` 设置：

```python
_C.data.dataset_root = '/data/kitti'
_C.output_root = '/data/lcrnet-output/baseline'
```

当前真实脚本名是 `data/Kitti/downsample_pcd.py`，仓库 `data/README.md` 中的 `downsample_pcd_kitti.py` 与源码不符。脚本以 0.3 m 体素下采样，输出 `downsampled_xyzi/<序列>/<帧号>.npy`；它会遍历 00–10，未下载的序列会跳过：

```bash
python data/Kitti/downsample_pcd.py
```

抽查一个训练 pair、一个验证 pair：两端 `.npy` 均存在，形状为 `N×4`，前 3 列是 XYZ，数值有限；标定和位姿行数覆盖所用帧号；训练、验证、测试清单的序列不交叉。保存每个清单的文件名、pair 数量和哈希。`generate_kitti_pairs.py` 当前写死了部分序列，`generate_kitti_pairs_mixed.py` 的输出条件也不能仅凭文件名认定与论文一致；正式生成前先核对脚本的序列范围、距离/overlap 条件及格式。已有仓库标注可优先用于流程验证。

## 3. 源码前置修正

这些是当前提交中能从源码确认的问题。先完成并提交修正，再以同一修正版运行基线与后续 PointCNN++ 模型。

1. **路径与划分。** `trainval_mixed.py` 把 `cfg.train.lc_text_root` 设为 `'mixed'`，而数据集用字符串 `dataset_root + lc_text_root` 拼路径；须改为 `'/mixed'`，并核对所有路径。正式实验还要统一修改 `datasets/loop_closure/kitti/dataset.py`、`datasets/loop_detection/kitti/dataset_overlap_half_online.py` 等处写死的训练序列，生成缺失的训练标注（现有检索 overlap ZIP 只有 02–09，没有 01）。
2. **配准验证。** `experiments/registration/trainval_mixed.py` 的 `val_step` 调用 `self.loss_func(output_dict)`，缺少 `data_dict`，应与训练步骤保持相同签名。验证集应关闭增广并使用独立的 pair 清单。
3. **检索预提取与训练。** 默认 `--train_mode=half` 需要预提取特征，但 `preextract/pre_extract_feature.py` 导入了不存在的 `place_recognition_dataset_initialization`，还写死权重和缓存目录。先修通预提取，确保特征来自本次基线配准权重；检索训练的 `val_step` 目前是 `pass`，必须补上验证。第二阶段加载配准权重时只迁移兼容的模型参数，避免恢复配准优化器和 epoch；确认编码器在检索阶段是否冻结并记录实际策略。
4. **权重选择。** 训练器只定期保存 `epoch-*.pth.tar`，不会自动产生 README 中的 `best-model-*.tar`。配准训练在第 30 轮以后每 5 轮才运行验证；mini 试运行若轮数更少，需临时增加验证频率。按固定验证指标选权重，保存所选 epoch 和原因。
5. **评测输出隔离。** 配准测试脚本会清空对应 feature 目录；检索测试保留旧描述子，评测器会复用已有的 `predicted_des_L2_dis.npz`。每次实验使用独立 `output_root`，重测时检查并清除该次运行的旧缓存，防止结果混用。

## 4. mini KITTI 端到端检查

建议先按[原仓库 README](LCR-Net/README.md#quick-demo)下载官方预训练权重并放入 `LCR-Net/weights/`，运行 `python demo/demo.py` 确认扩展和模型可加载。然后用固定的 mini 训练/验证清单执行下面两阶段。mini 数据至少包含可训练的配准 pair，以及有正例和负例的检索样本；只有几对相邻帧时，先验证配准与损失下降。

```bash
# 阶段 A：原始 KPConv 编码器 + 配准头
python experiments/registration/trainval_mixed.py

# 阶段 B：用选出的配准权重提取特征，再训练 NetVLAD 检索头
# 先完成第 3 节的预提取和模型参数加载修正。
python experiments/loop_detection/preextract/pre_extract_feature.py
python experiments/loop_detection/trainval_loop_detection.py --snapshot=/data/lcrnet-output/baseline/registration/snapshots/epoch-N.pth.tar --train_mode=half
```

两阶段均需看到有限损失和至少数次有效参数更新；配准损失总体下降，检索 triplet loss 有下降趋势；验证指标可计算、样本数非零。记录单次前向/反向和峰值显存。RTX 4090 24 GB 是否能容纳正式 30k 点配置，须用真实点云实测。mini 只判定流程与初步趋势，不与论文报告值直接比较。

## 5. 全量训练与权重合并

在固定协议和数据清单后，恢复正式 epoch、批量与增广设置。配准默认训练 150 epoch、batch size 1；检索默认 180 epoch。若因显存调整点数、检索样本数或批量，记录调整，并在后续 PointCNN++ 对照中采用同样设置。用验证集而非测试集选择配准和检索的 checkpoint。

```bash
python experiments/registration/trainval_mixed.py
python experiments/loop_detection/preextract/pre_extract_feature.py
python experiments/loop_detection/trainval_loop_detection.py --snapshot=/path/to/selected-registration.pth.tar --train_mode=half
python experiments/lcrnet/merge_model.py --model_reg=/path/to/selected-registration.pth.tar --model_ld=/path/to/selected-retrieval.pth.tar
```

README 原示例把第二个合并参数也写成 `--model_reg`；实际脚本要求 `--model_ld`。合并脚本写出当前目录的 `merged_model.tar`，须保存到本次 run 的独立目录，并检查检索阶段与配准阶段的编码器参数属于同一训练链。上述命令只有在第 3 节修正后才构成可用的正式训练流程。

## 6. 评测

先用固定权重和固定 pair 清单生成逐样本输出，再汇总指标。下面是原仓库入口；`--snapshot` 应指向本次训练的权重，而非仓库示例权重。

```bash
# 连续配准：KITTI 08–10，输出逐 pair 的 .npz
python experiments/registration/test_registration.py --snapshot=/path/to/merged_model.tar --dataset=kitti --reg_text_root=/icp10
python experiments/registration/eval.py --dataset=kitti --subset=continuous --method=lgr

# 闭环配准：KITTI 00；如评测 08，明确指定 --seq 8
python experiments/registration/test_loop_closure.py --snapshot=/path/to/merged_model.tar --dataset=kitti --seq 0 --lc_text_root=/loop_overlap0.3
python experiments/registration/eval.py --dataset=kitti --subset=loop --method=lgr

# 回环检索：KITTI 00 的逐帧全局描述子
python experiments/loop_detection/test_loop_detection.py --snapshot=/path/to/selected-retrieval.pth.tar --dataset=kitti --seq 0
```

检索脚本会调用旧 `eval_loop_detection_overlap_dataset.py`。该评测器当前固定 KITTI 00 真值、排除最近 100 帧、从第 150 帧开始扫描 PR 阈值，并把 **PR 曲线面积**打印成 `AUC`；这不能直接当作论文的 **ROC-AUC**。其文件名排序和缓存逻辑也需检查。正式指标应使用修正后的统一评测器，明确报告 ROC-AUC、F1max、Recall@1、Recall@1%，保存候选距离和每个查询的正例数量。mini 子集若不足 150 帧或缺少完整时间序列，不运行旧检索评测器来声称论文结果。

配准汇总至少报告有效 pair 数、RR、RRE/RYE、RTE，注明成功阈值、求解器和单位。当前 `registration/eval.py` 的 RRE/RTE 均值只统计成功样本；闭环论文主要报告的是 yaw 误差 RYE，不能把 RRE 列直接改名为 RYE。保留旧口径作为复现记录，同时从逐 pair 结果重新计算论文所需口径。测试集仅在模型与阈值已由验证集确定后用于最终报告。

## 7. 阶段一交付与进入下一阶段的条件

保存以下材料，供 PointCNN++ 对照直接复用：

- 代码提交哈希、`pip freeze`、GPU/驱动/CUDA 信息、训练命令与完整配置；
- mini 与全量的训练、验证、测试 pair 清单及数量；
- 配准阶段、检索阶段和合并权重的来源与哈希；
- 每轮训练/验证日志，逐 pair 配准结果、逐帧检索描述子与统一评测结果；
- 峰值显存、模型参数量、预处理和推理时间，以及失败样本列表。

进入 PointCNN++ 阶段的最低条件：原版在真实 KITTI 数据上可完成前向、反向、配准训练、检索训练与评测；验证指标有定义且样本数正确；权重与输出目录能追溯到同一配置。全量基线结果完成后，后续模型必须复用相同的数据清单、评测器和硬件设置。
