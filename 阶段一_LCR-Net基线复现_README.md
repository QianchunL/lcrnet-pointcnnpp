# 阶段一：原版 LCR-Net 跑通与 mini KITTI 验证

本阶段只使用 **原版 LCR-Net（KPConv 编码器）**。先用官方 `best-model-mixed.tar` 检查推理，再从头训练一个 mini KITTI 基线，确认配准和检索流程、损失及显存正常。PointCNN++ 的 mini 实验属于阶段二；两版模型的全量训练与正式评测属于阶段三。官方权重的输出不能当作自己训练的 baseline 成绩。

本指南按仓库当前源码编写，尚未在你的 RTX 4090 实例上实跑。原仓库有几处需修正的路径和验证逻辑，下文标明了位置；遇到对应步骤时先完成修正。命令默认从项目总仓库开始执行。

## 1. 开机前准备

- GitHub 总仓库已推送；服务器有能写入的持久化存储，用于 KITTI、模型权重、缓存与训练输出。不要把这些文件放在 50GB 系统盘。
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
python -m pip install numpy scipy open3d easydict einops faiss-cpu scikit-learn matplotlib tqdm tensorboard ipython
MAX_JOBS=4 python setup.py build develop
python -c "import utils.ext; print('LCR-Net extension OK')"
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

官方 demo 自带几帧 `.npy`，不用先下载 KITTI。当前 `experiments/lcrnet/datasets/loop_closure/kitti/dataset_demo.py` 的 `__getitem__` 在未指定 `gt_text_root` 时使用了未赋值的局部变量 `dataset_root`。运行前在该函数的 `else:` 分支加入 `dataset_root = self.dataset_root`，再执行：

```bash
python demo/demo.py
```

检查是否打印 L2 描述子距离与 4×4 位姿矩阵，输出无 NaN/Inf。这里验证的是安装和官方模型推理，**不代表自己完成训练**。这处本地修正应提交到你的 LCR-Net fork 后再更新总仓库的子模块指针；在 fork 建立前，先保留修改记录。

## 4. mini KITTI 数据

原始 KITTI odometry 见 [官方数据页](https://www.cvlibs.net/datasets/kitti/eval_odometry.php)。当前源码读取的路径如下；`KITTI_ROOT` 必须改为实际持久化存储路径。

```text
KITTI_ROOT/
├── sequences/05/velodyne/000000.bin
├── sequences/02/velodyne/000000.bin
├── calib/sequences/{05,02}/calib.txt
├── semantic-kitti-labels/dataset/sequences/{05,02}/poses.txt
├── downsampled_xyzi/{05,02}/000000.npy
├── mixed/05.npz
├── mixed/02
└── overlap/overlap-based_gt_pairs/5_*.npz
```

仓库 `LCR-Net/assets/data/kitti/` 提供部分配准与检索标注。将 `registration/mixed/*.npz` 和 `registration/icp10/02` 复制到数据存储；将 `loop_detection/overlap/overlap-based_gt_pairs.zip` 解压到 `KITTI_ROOT/overlap/`。`mixed/05.npz` 是训练清单；验证加载器要求 `mixed/02` 为**文本 pair 清单**，可从 `icp10/02` 选取存在的 pair 制作，不能把 `.npz` 改名成文本。

若只下载部分帧，还要过滤 `mixed/05.npz` 与检索正负例，使其中每个帧号都能找到点云；否则建议先下载完整 05 和 02 两条序列，以减少首轮数据脚本修改。数据目录 `calib` 与 `semantic-kitti-labels` 是源码实际路径，不要只准备 `.bin`。

在 `experiments/lcrnet/config_model.py` 设置实际路径：

```python
_C.data.dataset_root = '/data/kitti'
_C.output_root = '/data/lcrnet-output/stage1-baseline'
```

然后执行真实存在的下采样脚本：

```bash
python data/Kitti/downsample_pcd.py
```

该脚本遍历 00–10，未下载的序列会跳过。抽查训练和验证 pair：两端 `downsampled_xyzi/<序列>/<六位帧号>.npy` 均存在、形状为 `N×4`、数值有限，位姿与标定覆盖对应帧号。保存 mini 清单及其数量，阶段二沿用同一清单。

## 5. 从头训练原版 mini 基线

这是**新的训练**：不要传入官方 `best-model-mixed.tar` 作为训练结果。当前源码直接运行前须做以下最小修正：

1. `experiments/registration/trainval_mixed.py` 将 `cfg.train.lc_text_root = 'mixed'` 改为 `'/mixed'`，因为数据集用字符串拼接 `dataset_root + lc_text_root`。
2. 同文件的 `val_step` 把 `self.loss_func(output_dict)` 改为 `self.loss_func(output_dict, data_dict)`。
3. `experiments/lcrnet/datasets/loop_closure/kitti/dataset.py` 的 mini 训练序列先设为 `[5]`，验证仍为 `[2]`。正式全量对照时另行固定无泄漏划分。
4. mini 试运行的 epoch 与验证频率在配置中暂时缩小；默认配准训练 150 epoch，且第 30 轮以后每 5 轮才验证。记录这些临时设置，不能把 mini 指标当成正式结果。

准备好 `mixed/05.npz` 与文本 `mixed/02` 后，从 LCR-Net 根目录运行：

```bash
python experiments/registration/trainval_mixed.py
```

检查至少数次参数更新、有限的训练/验证损失、下降趋势、保存的 `epoch-*.pth.tar`，并记录真实点云前向/反向的峰值显存。当前训练器不会自动产生名为 `best-model-*.tar` 的文件；从验证结果手动选权重并记录 epoch。

### 检索训练与 mini 评测

原版完整模型还有第二阶段 NetVLAD 检索训练。当前 `preextract/pre_extract_feature.py` 导入了不存在的初始化类，并写死权重路径；检索训练 `val_step` 仍为 `pass`。先修通“使用**本次配准权重**预提取 → 只加载兼容模型参数 → 检索验证”，再运行：

```bash
python experiments/loop_detection/preextract/pre_extract_feature.py
python experiments/loop_detection/trainval_loop_detection.py --snapshot=/path/to/selected-registration.pth.tar --train_mode=half
```

不要直接用配准训练的 `--snapshot` 恢复第二阶段优化器和 epoch。检索正负样本必须来自同一训练序列池。mini 阶段可以检查 triplet loss 和少量候选排名；原检索评测器假定 KITTI 00 连续帧、排除最近 100 帧，短 mini 子集不适合据此报告论文 AUC。配准 mini 评测至少保存每对估计位姿、真值位姿、成功/失败及 RRE/RTE，说明 pair 数与阈值。

## 6. 本阶段完成条件与下一步

- 官方 `best-model-mixed.tar` 的 demo 推理成功，能输出描述子距离和位姿。
- 原版 mini 配准从头训练可更新参数、损失有限且有下降趋势；验证样本与训练样本独立。
- 检索训练流程经过修正后可产生有效 loss 与验证结果；若尚未完成，明确记录阻塞点，不把阶段一标为完成。
- 保存代码提交哈希、环境版本、mini pair 清单、配置、日志、所选权重与峰值显存。

下一阶段在**相同 mini 清单**上接入 PointCNN++。最后才按统一训练/验证/测试划分，分别从头训练原版和改进版并做全量评测。详细的全量实验设计保留在 [完整实验方案](LCR-Net_PointCNN++完整实验方案.md)。
