# LCR-Net / PointCNN++ 存储规划与迁移

本说明对应服务器项目 `/workspace/lcrnet-pointcnnpp`、当前 mini 数据 `/workspace/mini_dataset` 和输出 `/workspace/lcrnet-output`。先完成正在运行的预提取，再迁移；不要在写入数据或 checkpoint 时切换目录。

## 1. 推荐的盘与目录

| 位置 | 放置内容 | 原因 |
| --- | --- | --- |
| 系统盘（当前 50GB） | Git 总仓库与子模块、`py310` 环境、编译扩展、少量临时文件 | 代码和环境可重建；保持系统盘有余量 |
| 持久化数据盘 | 原始 KITTI、位姿与标定、下采样点云、配对标注、**两版骨干的特征缓存**、训练输出和 checkpoint | 随帧数与实验次数增长；路径和容量由数据盘管理 |
| 实例外备份 | 关键 checkpoint、配置、代码提交、指标、日志与清单 | 数据盘与系统盘分离不等于备份 |

不要把 PointCNN++ 特征放回系统盘。原版 KPConv 和 PointCNN++ 的局部描述子都按模型、配准权重哈希、数据划分和缓存精度隔离。PointCNN++ 输出的点数与维度可能不同，实际占用需用代表性帧测量，不能直接套用 KPConv 的每帧大小。

假设持久化盘的**实际挂载点**为 `/mnt/lcrnet-data`（以下用 `DATA_MOUNT` 表示；不要把这个示例路径当作已经挂载）。推荐布局：

```text
/mnt/lcrnet-data/lcrnet/
├── datasets/
│   ├── kitti-mini/
│   │   ├── sequences/02,05/velodyne/     # 原始 .bin
│   │   ├── poses/                         # 位姿
│   │   ├── calib/, semantic-kitti-labels/ # 现有兼容路径及相对软链接
│   │   ├── downsampled_xyzi/              # 下采样 .npy
│   │   ├── mixed/, overlap/               # 配准/检索标注
│   │   ├── feature(kpconv4)/              # 原版缓存：<权重哈希>-fp16/fp32
│   │   └── feature(pointcnnpp)/           # 将来的 PointCNN++ 缓存
│   └── kitti-full/                        # 全量阶段另建，独立清单与划分
└── runs/
    ├── stage1-baseline/                   # 训练日志、指标、checkpoint
    ├── stage2-pointcnnpp/
    └── stage3-full/
```

目前的 mini 检索脚本仍从 `数据根目录/feature(kpconv4)/` 读取缓存，所以原版目录保持在 `kitti-mini` 内最省适配工作。PointCNN++ 接入时应给它自己的缓存目录与 manifest，避免复用原版特征文件。

## 2. 迁移前先量容量

当前两帧 KPConv 特征样例：FP32 约 6MB/帧，FP16 约 3MB/帧；02、05 共 7422 帧。仅以这两个样例粗估，整套 FP16 缓存约 22GB、FP32 约 44GB；实际以完整缓存统计为准。系统盘现有 50GB、迁移前约 28GB 可用，已不适合同时放两版缓存。预提取脚本在剩余空间低于 4GiB 时会停止。

数据盘选型先按下式估算，并用代表性帧实测修正：

```text
所需容量 ≈ 原始点云 + 下采样点云 + 同时保留的各版特征缓存
         + checkpoint/日志 + 迁移及重跑临时空间 + 空闲余量
```

全量阶段序列更多，而且如果两版都保留 FP32 描述子，缓存会明显增加。建议先确定全量训练/验证/独立测试的序列和点云文件数，再对每版抽取前段、中段、后段若干帧测量缓存大小，按实测分布与峰值估算。不要仅凭 mini 两帧样例购买容量。若成本有限，可把特征缓存视为可重建产物，优先保留原始数据、下采样数据、标注、权重与结果；但重建会耗费 GPU 时间。对频繁重跑的实验，把两版缓存都放在持久化数据盘更省时间。若单盘容量或 I/O 不足，再加第二块数据盘专放**活跃特征缓存**，仍不要占用系统盘。

## 3. 不中断实验的迁移顺序

**先等待当前 `preextract` 进程结束。**检查 `/workspace/lcrnet-output/stage1-baseline/preextract.log`，以及 `feature(kpconv4)/<哈希>-fp16/manifest.json` 中 `complete: true`。若提前达到 4GiB 保护阈值，先扩容/挂盘，再继续执行同一预提取命令；它会跳过已有文件。迁移训练输出时也须确认没有训练或汇总进程正在写文件。

先查明挂载点确为独立持久化盘：

```bash
DATA_MOUNT=/mnt/lcrnet-data  # 改成云平台显示的实际挂载点
findmnt -T "$DATA_MOUNT"
df -h "$DATA_MOUNT" /workspace
du -sh /workspace/mini_dataset /workspace/lcrnet-output
```

如果 `findmnt` 显示的仍是系统盘 `overlay`，先处理挂载，不要开始复制。推荐在数据盘上保留与现有脚本兼容的 `/workspace` 入口：完整复制并校验后，把原目录重命名为系统盘备份，再建立软链接。这样 `configure_lcrnet_mini.py` 既有路径和当前权重路径无需手改源码。

```bash
mkdir -p "$DATA_MOUNT/lcrnet/datasets/kitti-mini" "$DATA_MOUNT/lcrnet/runs"
rsync -aH --numeric-ids --info=progress2 /workspace/mini_dataset/ "$DATA_MOUNT/lcrnet/datasets/kitti-mini/"
rsync -aH --numeric-ids --info=progress2 /workspace/lcrnet-output/ "$DATA_MOUNT/lcrnet/runs/"
```

`rsync -a` 会保留软链接本身；当前数据根目录内部的相对链接应随整个目录一起迁移。复制后检查文件差异与关键权重哈希。校验可能需要重新读取几十 GB 文件，属于正常的磁盘 I/O：

```bash
rsync -aHc --dry-run --itemize-changes /workspace/mini_dataset/ "$DATA_MOUNT/lcrnet/datasets/kitti-mini/"
rsync -aHc --dry-run --itemize-changes /workspace/lcrnet-output/ "$DATA_MOUNT/lcrnet/runs/"
sha256sum /workspace/lcrnet-output/stage1-baseline/registration/best-val-RR.pth.tar
sha256sum "$DATA_MOUNT/lcrnet/runs/stage1-baseline/registration/best-val-RR.pth.tar"
```

两条 `rsync --dry-run` 不应报告需传输的文件，两个 SHA-256 必须相同。若有差异，先重跑相应复制命令并重新校验。**不要使用 `--delete`**，也不要在验证前清理系统盘原件。

确认写入进程已停、复制校验通过后，才做可回退的路径切换。如果 `*.system-backup` 已存在，先核查，不要运行下面的 `mv`：

```bash
test ! -e /workspace/mini_dataset.system-backup
test ! -e /workspace/lcrnet-output.system-backup
mv -T /workspace/mini_dataset /workspace/mini_dataset.system-backup
ln -s "$DATA_MOUNT/lcrnet/datasets/kitti-mini" /workspace/mini_dataset
mv -T /workspace/lcrnet-output /workspace/lcrnet-output.system-backup
ln -s "$DATA_MOUNT/lcrnet/runs" /workspace/lcrnet-output
readlink -f /workspace/mini_dataset
readlink -f /workspace/lcrnet-output
findmnt -T "$(readlink -f /workspace/mini_dataset)"
test -s /workspace/lcrnet-output/stage1-baseline/registration/best-val-RR.pth.tar
```

再抽查 02/05 原始 `.bin`、下采样 `.npy`、标注、feature manifest、训练日志和 checkpoint。保留 `*.system-backup` 直到所有检查与一次短测通过。需要回退时先把新软链接改名移开，再把 `*.system-backup` 改回原名；不要覆盖任何一侧的新数据。清理备份前，确认关键权重和结果已另存到实例外。系统盘只有在清理旧副本后才会释放空间。

## 4. FP16 mini 与 FP32 正式实验

当前 mini 预提取是**FP32 编码器计算，FP16 特征落盘，检索训练读取后转回 FP32**。后一步不能恢复写盘时舍弃的精度。全量对照若要求 FP32 局部描述子，必须保留原始/下采样点云与对应配准 checkpoint，从点云重新运行编码器，并直接保存 FP32 特征；不能把旧 FP16 缓存仅转换数据类型后称为 FP32 结果。参见 [PyTorch dtype 文档](https://docs.pytorch.org/docs/stable/tensor_attributes.html)。

mini 检索脚本已支持独立的 FP32 缓存命名空间；数据盘就绪后，可用相同 05/02 数据先验证流程：

```bash
cd /workspace/lcrnet-pointcnnpp
REG_CKPT=/workspace/lcrnet-output/stage1-baseline/registration/best-val-RR.pth.tar
python scripts/lcrnet_retrieval_mini.py preextract --checkpoint "$REG_CKPT" --feature-dtype float32 --limit 2
# 检查输出目录 <权重哈希>-fp32/ 的样例体积和数据盘剩余空间
python scripts/lcrnet_retrieval_mini.py preextract --checkpoint "$REG_CKPT" --feature-dtype float32
python scripts/lcrnet_retrieval_mini.py train --checkpoint "$REG_CKPT" --feature-dtype float32 --epochs 10
```

FP32 和 FP16 缓存分别保存在 `<权重哈希>-fp32`、`<权重哈希>-fp16`，不会混用。上述命令只覆盖当前 05/02 mini 流程；全量训练仍需按正式划分扩展数据加载、特征提取、训练与独立评测。全量阶段还须明确记录模型权重、缓存、矩阵运算和 AMP/TF32 的精度设置；“FP32 缓存”本身不保证所有 GPU 内部运算都严格使用 FP32，参见 [PyTorch 矩阵精度说明](https://docs.pytorch.org/docs/stable/generated/torch.set_float32_matmul_precision.html)。

## 5. 可复现记录与备份

每次特征提取保存：总仓库及子模块提交、数据清单与帧数、配准 checkpoint 的 SHA-256、缓存 dtype、manifest、命令、日志、环境版本和输出目录。每次训练保存：配置、随机种子、训练与验证指标、所选 checkpoint 及其哈希。05 是 mini 训练，02 是 mini 验证；不要把 02 结果当独立测试或论文全量结果。

数据盘用于容量与持久化，**不是备份**。至少把选出的权重、配置、清单、JSON/CSV、曲线和日志复制到实例外的可靠位置；原始数据若能从可信来源重获，也应保留下载来源及校验信息。大特征缓存可以按 checkpoint 与 manifest 重建，但重建时间需计入实验计划。

迁移命令中 `rsync -a`、`--checksum`、`--dry-run` 的行为参考 [rsync 官方手册](https://download.samba.org/pub/rsync/rsync.1)。
