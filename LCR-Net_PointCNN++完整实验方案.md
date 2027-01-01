# LCR-Net × PointCNN++：实现与完整实验方案

> **当前执行范围：mini 第二阶段 P1。** 05 训练、02 验证；02 用于选权重，不是独立测试集。第一阶段原版 baseline 已完成：配准第 10 轮 RR 0.991632，检索第 10 轮 sampled rank-1 0.995955；待补峰值显存和外部备份。第二阶段尚未运行，先解决锁定 CUTLASS 下载、编译扩展及算子短测。
>
> **接入决策：只替换 KPEncoder，保留 Vote_Encoder 和 KPDecoder。** Vote_Encoder 的 KPConv 替换为可选后续扩展；解码器替换不是必做实验。当前只有方案和单层算子短测，完整适配器尚未实现或通过 GPU 验证。
>
> 实施接口、双帧特征布局、原架构/目标架构对照和验收顺序以 [代码梳理与接入方案](代码梳理与接入方案.md) 为准。下文全量实验、额外数据集与部署建议是后续规划，不代表本阶段已执行或需要立即执行；历史价格与环境建议不视为当前报价或服务器实测状态。

本方案对应本地 `LCR-Net/` 与 `pointelligence/` 的当前源码版本。研究问题是：**在保持 LCR-Net 检索与配准任务定义、训练数据和评测条件一致时，将 KPEncoder 换为 PointCNN++ 原生点卷积编码器，能否改善精度、速度或显存？** 先完成受控的骨干替换，再研究是否扩展到投票模块。参考：[LCR-Net 论文](https://arxiv.org/pdf/2309.08086)、[PointCNN++ 论文](https://arxiv.org/abs/2511.23227)、两个仓库的 README。

## 1. “只替换 KPEncoder”到底意味着什么

**对骨干消融，算法边界是只替换 KPEncoder。对可运行的代码，不止改一个类。** `KPEncoder` 的返回值是四个按 `data_dict['points'][s]` 排列的逐点特征，通道为 `128/256/512/1024`。Transformer 与 NetVLAD 使用最粗层 1024 维，投票模块接收 Transformer 的 256 维，`KPDecoder` 用四层跳连并输出 128 维细点特征。直接使用 Pointelligence 的 `models/resnet.py` 不可行：它自行采样，最后做全局池化和分类。应写一个保持 LCR-Net 输入输出契约的 PointCNN++ 多尺度编码器。

需要同步改的入口与配套代码：

| 部分 | 必要动作 |
| --- | --- |
| 训练配准模型 `LCRNet_Matching.py` | 将 `self.encoder` 设为可配置的 `KPEncoder` / `PointCNNEncoder`，核对最粗层 1024 维和梯度。 |
| 训练检索模型 `LCRNet_GlobalDescrition.py` | 使用相同编码器；第二阶段按选定策略冻结已训练编码器，只训练 NetVLAD，防止改坏配准特征。 |
| 组合推理模型 `LCRNet.py` | 使用同一编码器配置，确认检索和配准读取同一套权重。 |
| 预提取 `preextract/LCRNet_backbone.py` 与脚本 | 若使用 `half/offline` 检索训练，必须用**新编码器的当前 checkpoint**重新提取特征，并用分开的缓存目录。 |
| 配置、checkpoint 与评测 | 加骨干类型、点卷积 kernel/半径、输出目录；重新训练或只迁移兼容的头部参数，不能把 KPEncoder 权重或旧优化器状态当作新编码器初始化。 |

`Vote_Encoder` 中仍有 KPConv 残差块，`KPDecoder` 在锁定版本中没有调用 KPConv 空间卷积，使用 unary 层、跳连和最近邻上采样。其实际输入为 `128/256/512/256`：最粗层 1024 维编码特征已经被 Transformer 的 256 维输出替换。因此“只换 KPEncoder”的模型应准确称为 **PointCNN++ 骨干 + LCR-Net 其余模块**。如果最终目标是完全去掉 KPConv，再增加 `Vote_Encoder` 的点卷积替换，作为独立消融，不与第一阶段改动混在一起。源码入口见 `LCR-Net/experiments/lcrnet/backbone4.py`、三个 `model_family` 模型、`pointelligence/layers/conv.py` 与 `layers/triplets.py`。

## 2. 编码器实现契约

1. 保留 LCR-Net 四层点坐标、`lengths` 和上采样索引。每层检查 `len(features[s]) == len(points[s]) == sum(lengths[s])`，并保持 ref/src 的拼接顺序。
2. PointCNN++ 的稀疏卷积需 `(i,j,k)` 三元组；`build_triplets_segmented` 可用输入层点、输出层查询点及各自的 `sample_inds`/`sample_sizes` 构造。跨层输出必须与 LCR-Net 预计算的 `points[s+1]` 同序；同层卷积以 `points[s]` 为输入和查询。边不得跨扫描帧。
3. 从小核（如 3³ tap）和合理的物理半径开始在验证集调参。LCR-Net 的 KPConv `kernel_size=15` 是 15 个核点，不等于 PointCNN++ 的 15³ 个 tap；直接照抄会造成规模和显存失控。记录有效邻居数、空邻域比例、四层点数与耗时。
4. 保持 1 维输入特征、`128/256/512/1024` 输出、Transformer 输入 1024、NetVLAD 输入 1024、细点输出 128。若改变通道数，要把投影层参数量与性能变化单列为另一实验。
5. 先用一对真实 KITTI 点云检查前向形状、反向梯度、有限损失、完整配准与检索推理，再跑全量训练。随机小张量只用于接口检查，不能替代真实稀疏几何测试。

第一版保留原数据层的采样点，因此比较较为干净；PointCNN++ 自采样编码器可作为后续第二种设计，但需同步重写四层点表和解码映射。若追求点卷积的端到端效率，还应单独报告保留 LCR-Net CPU 邻域预处理对总耗时的影响。

## 3. 数据、环境和可复现设置

**运行环境。** 准备 Linux + NVIDIA GPU 的独立环境；记录 GPU 型号、显存、驱动、CUDA、PyTorch、Triton、Open3D、FAISS、Python 版本和 Git 提交。LCR-Net README 给出 Ubuntu/CUDA 环境，Pointelligence 的 CUDA 扩展安装见其 `README.md`、`extensions/README.md`。先让原模型和新模型在**同一环境**运行；不要把论文 GTX 3090 上的毫秒数直接与其他硬件上的新模型毫秒数作提升率。本地 macOS 当前无 PyTorch/CUDA，尚未执行训练。

**数据目录。** 在 `experiments/lcrnet/config_model.py` 设置实际 `dataset_root`、其他数据集根路径和 `output_root`。KITTI 至少需 `sequences/<seq>/velodyne/*.bin`、校准/位姿文件、`downsampled_xyzi/<seq>/*.npy`、配准 pair/transform 文件、回环 pair 文件、检索 overlap 标注。`data/Kitti/downsample_pcd.py` 可生成 0.3 m 下采样点；`data/Kitti/generate_kitti_pairs.py`、`generate_kitti_loop_pairs.py`、`generate_kitti_pairs_mixed.py` 可作 pair 生成参考。先核对输出文件格式与文件名，再批量生成；`data/README.md` 里的某些脚本名与实际文件名不一致。

**拆分必须先固定。** 论文主实验描述 KITTI 01、03–07 训练，02 验证，00、08–10 测试；其他数据集作跨域测试。当前源码的部分训练类却写死不同序列（例如回环配准训练 `[5,6,7,9]`，检索在线训练 `[3,4,5,6,7,8,9]`）。先决定并在配置中固化一套协议：

- **主协议：论文主模型拆分**，训练 01、03–07，验证 02，测试 00、08–10；所有 baseline 与新模型使用同一 pair 清单。训练 mixed pair 包含连续 0–10 m 及 overlap >0.3 的回环对，检索训练用 overlap >0.3 对。论文的特定任务 `LCR-Net†`、`LCR-Net⋄` 是另一套训练拆分，不与主模型混算。
- **源码复现协议（可选）：** 如先为调通代码保留写死序列，要单独命名并公开序列清单；不能把它的结果标成论文主协议，也不能在同一表中直接对比不同训练拆分。

对每个 pair 清单保存序列、帧号、真值变换、overlap、生成脚本版本和文件哈希；检查 train/val/test 帧和 pair 没有意外重叠。固定随机种子、30k 点上限、增广、batch size、训练 epoch、优化器、权重选择规则。原配置注册训练 150 epoch、检索 180 epoch；`--train_mode online` 会换配置为 130 epoch。受控比较先采用相同设置，必要的显存调整要同时作用于两组并记录。

## 4. 训练与评测的操作顺序

以下命令以 `cd /path/to/LCR-Net` 为前提；实际执行前需完成上一节的路径、拆分与脚本修复。`<...>` 表示实验产物，不是仓库自带文件。

| 阶段 | 操作 | 核验产物 |
| --- | --- | --- |
| 环境检查 | 安装 LCR-Net 扩展、Pointelligence 扩展；跑 Pointelligence 的相关算子单测与一对真实扫描 smoke test | CUDA 扩展可导入，四层形状与梯度正确 |
| 数据准备 | `python data/Kitti/downsample_pcd.py`；按主协议生成并核验 `mixed`、`icp10`、`loop_distance4`/`loop_overlap0.3`、overlap GT | 清单计数、序列分布、路径与真值变换一致 |
| 基线训练 | `python experiments/registration/trainval_mixed.py`，在配置中选 `kpconv` | 原模型配准 checkpoint、训练日志 |
| 新骨干训练 | 同一命令，配置选 `pointcnnpp`，独立输出目录 | 新模型配准 checkpoint；记录每 epoch 损失与验证 RR |
| 检索特征准备 | 选定各自的配准 checkpoint，若使用半在线/离线模式，分别运行修复后的预提取脚本，输出到带 `run_id` 的目录 | 每帧 1024 维粗特征，编码器版本与 checkpoint 元数据 |
| 第二阶段训练 | `python experiments/loop_detection/trainval_loop_detection.py --snapshot=<registration_checkpoint> --train_mode=half`，分别训练 NetVLAD | 检索 checkpoint；验证集 F1max/Recall@1 用于选 epoch |
| 合并权重 | `python experiments/lcrnet/merge_model.py --model_reg=<registration_checkpoint> --model_ld=<retrieval_checkpoint>`；修改输出文件名，严格核对同一骨干的参数哈希 | 每个 run 一份组合 checkpoint |
| 回环检索 | `python experiments/loop_detection/test_loop_detection.py --snapshot=<merged_checkpoint> --dataset=kitti --seq 0`，Ford 同理；再运行修订后的检索 evaluator | 全帧描述子、候选排名、ROC/PR 曲线和指标 |
| 回环配准 | `python experiments/registration/test_loop_closure.py --snapshot=<merged_checkpoint> --dataset=kitti --seq 0 --lc_text_root=/loop_overlap0.3`；按需重复 seq 08 和 `/loop_distance4`；`python experiments/registration/eval.py --dataset=kitti --subset=loop --method=lgr` | 每对估计变换、成功/失败标志、聚合指标 |
| 连续配准 | `python experiments/registration/test_registration.py --snapshot=<merged_checkpoint> --dataset=kitti --reg_text_root=/icp10`；`python experiments/registration/eval.py --dataset=kitti --subset=continuous --method=lgr` | KITTI 08–10 逐对及聚合结果；扩展到其他数据集 |

原测试脚本的 `main()` 含默认权重路径，但 `--snapshot` 会覆盖它；训练用 `--snapshot` 加载时原 `BaseTrainer.load_snapshot` 还会尝试恢复优化器/epoch，**新骨干首次训练或第二阶段迁移时应提供单独的“只载入兼容模型参数”入口**，不要继承旧优化器与 epoch。不能只用 `strict=False` 掩盖权重缺失；要输出已加载、缺失、形状不符的键及参数数量。检索阶段应冻结骨干，并确认旧缓存没有参与新模型训练。

## 5. 所有需要对比的指标与口径

主表同时列 **KPConv 基线** 与 **PointCNN++ 骨干** 的实际复现实验值；论文原值另列“文献参考”，不把它当成同机测量值。每个值带数据集、序列、pair 集、求解器、成功阈值、分母及单位。建议以逐样本 CSV/JSON 为唯一汇总来源，另保存运行配置和 checkpoint ID。

| 任务 | 主指标 | 明确口径与操作 |
| --- | --- | --- |
| 候选检索：KITTI 00、Ford | **ROC-AUC、F1max、Recall@1、Recall@1%** | overlap >0.3 为正例，排除最近 100 帧；每个查询帧按最相似候选及其距离做检测曲线。F1max 按测试曲线扫描阈值，另报告由验证集固定阈值得到的实际部署 F1。Recall@1% 的候选库大小与取整规则固定并写明。报告 PR-AUC/AP 和完整 PR/ROC 曲线作补充。 |
| 闭环配准：KITTI 00/08、KITTI-360 02/09 | **RR、RTE(m)、RYE(°)** | 分开报距离 <4 m 与 overlap >0.3 两个 pair 集。论文闭环主指标用 yaw 误差 RYE；同时加报全 3D RRE。RR 按指定角度与平移阈值统计，RTE/RYE 同时报成功样本均值与全样本分布。 |
| 连续配准：KITTI 08–10、KITTI-360、Apollo、Ford、MulRan | **RR、RRE(°)、RTE(cm)** | 固定 pair 清单及 5°/2 m 成功阈值；每数据集单独报告。区分 LGR 与 RANSAC，不能将两种求解器的 RR/误差放在同一条件下比较。 |
| 匹配诊断 | 粗匹配 PIR/Recall/Hit ratio、细匹配 IR、FMR、对应点数 | 细点 IR 至少报告 0.1/0.3/0.6 m 三个半径；FMR 定义为 IR 达到 0.05 的 pair 比例。按有效 pair 数计数，空匹配单列。 |
| 效率 | 检索单帧描述子时间、候选检索时间、配准预处理/编码器/投票匹配/求解器时间、端到端延迟、吞吐、峰值 GPU 显存、模型参数量 | 同 GPU、同点数分布、同 batch、同精度；热身后计时并 `torch.cuda.synchronize()`，同时给均值、P50、P95。将 Pointelligence 的算子加速与完整 LCR-Net 端到端加速分别报告。 |
| 完整 SLAM（若完成集成） | APE（RMSE/中位数/P95）、回环正确率、重定位成功率和延迟 | LCR-Net 仓库没有现成的 A-LOAM 集成评测脚本。要复现论文系统实验，需另建固定前端、关键帧和图优化配置，再做轨迹对齐；这属于独立扩展实验，不能用 pair 配准 RR 代替。 |

重要口径差异：论文的候选检索 AUC 明确写的是 **ROC-AUC**，现有 `eval_loop_detection_overlap_dataset.py` 的 `plotPRC()` 实际算的是 **PR 曲线下面积**，不能把其 `AUC` 直接与论文 Table I 的 AUC 对齐。论文闭环用 **RYE**，当前 `registration/eval.py` 聚合的是全 3D **RRE**。正式评测须新建或修订统一 evaluator，同时保留旧指标并重命名，避免混淆。`registration/eval.py` 目前只在成功样本上统计误差均值，应保留该数用于复现，并补充所有 pair 的均值/中位数/P95 与失败数。论文和源码指标定义分别见 [论文 VI-B 至 VI-E](https://arxiv.org/pdf/2309.08086)、`LCR-Net/experiments/loop_detection/eval_loop_detection_overlap_dataset.py` 和 `LCR-Net/experiments/registration/eval.py`。

## 6. 必须先修的评测与训练陷阱

1. **缓存隔离：** 检索 evaluator 若发现 `predicted_des_L2_dis.npz` 会直接读取旧结果；检索测试脚本也不清空输出。按 `run_id/dataset/seq` 分目录，重算前检查对应 checkpoint ID，严禁跨模型复用距离缓存。配准测试脚本会清空其特征目录，不能让 baseline 和新模型共用输出路径。
2. **检索 evaluator 完整性：** 现有 PR 扫描从帧 150 开始，而 Recall@N 从 0 开始；距离阈值只扫 `[0,1)`，且 `compute_AP` 与 PR-AUC 的定义不同。统一评测应明确同一查询集合、处理零正例和空候选、对所有分数排序求 ROC/PR 曲线，并在验证集固定阈值。`Top 1%` 使用实际候选库大小，不能照搬脚本写死的 KITTI `45`、Ford `38`。
3. **预提取脚本：** 现有 `pre_extract_feature.py` 导入的 `place_recognition_dataset_initialization` 在当前 `dataset_loop_detection.py` 中找不到；脚本还有写死 checkpoint、`feature(kpconv4)` 目录。应先修通并改成骨干名称/运行 ID 独立缓存。
4. **训练验证：** 检索训练脚本的 `val_step` 是 `pass`，配准训练的 `val_step` 调用损失时缺少 `data_dict`。训练到 30 epoch 后每 5 epoch 调用验证；应修复并明确“最佳模型”依据。若使用半在线检索，先核对正/负样本特征均来自同一冻结骨干。
5. **数据脚本：** `generate_kitti_pairs.py` 当前写死 `DATA_FILES=[10]`，无法直接生成完整 KITTI 清单。`generate_kitti_pairs_mixed.py` 会调用距离阈值 10 m 的回环对生成器，不能据文件名就认定它实现了论文的 overlap >0.3 训练条件。数据生成与论文/源码的序列拆分需核对并记录；代码中某些数据路径是作者机器的绝对路径。
6. **权重合并：** README 的合并示例第二个选项写成 `--model_reg`，实际脚本需要 `--model_ld`；脚本写死输出 `merged_model.tar`。增加按运行 ID 输出并验证两个阶段的 encoder 权重一致，否则组合模型的检索和配准结果不属于同一骨干。

这些修复应对 KPConv baseline 和 PointCNN++ 新模型同时生效，然后重新评估两者，确保差异不是评测器改动造成。

## 7. 实验矩阵与最终交付

| 组别 | 编码器 | 投票模块 | 检索训练 | 用途 |
| --- | --- | --- | --- | --- |
| B0 | 原 KPEncoder | 原 KPConv VoteEncoder | 冻结编码器 + NetVLAD | 同环境复现基线 |
| P1 | PointCNN++ 四层编码器 | 原 KPConv VoteEncoder | 冻结编码器 + NetVLAD | **主实验：只替换 KPEncoder** |
| P2（可选扩展） | PointCNN++ 四层编码器 | PointCNN++ 投票后聚合 | 冻结编码器 + NetVLAD | 完全去除特征路径中的 KPConv，单独消融 |
| P3（可选） | PointCNN++ 自采样编码器 | 与 P2 一致 | 冻结编码器 + NetVLAD | 检验原生采样/几何算子的增益与代价 |

先在验证集选 PointCNN++ 半径、层数和 kernel，**测试集只运行冻结配置**。B0/P1 至少使用相同三组随机种子，报告均值±标准差；若训练成本受限，也要公布每组固定种子和单次结果，不宣称统计显著性。主表含前述每项指标和效率；附表给每个序列、两种闭环 pair 集、LGR/RANSAC、成功/失败条件下的误差。保存逐 pair 结果、检索候选列表、曲线数据、失败样本可视化、命令、配置、提交哈希、环境信息与 checkpoint。论文原始数值只用于外部参照，核心结论来自 B0 与 P1 的同条件重跑。

完成条件：P1 通过真实点云前向/反向与四层对齐检查；B0/P1 使用同一数据清单、评测器与硬件完成检索、闭环和连续三类主任务；所有主指标和效率数据均可由保存的逐样本结果重新汇总。P2 和完整 SLAM 是扩大研究范围的后续阶段，分别单列结论。

## 8. AutoDL 选卡与部署

**建议分两段租用。** 先租单卡 RTX 4090 24 GB 用 1–2 小时完成环境、编译、真实点云前向/反向和峰值显存测试；若原始 30k 点训练配置稳定且峰值低于约 20 GB，可继续在同卡训练。若接近上限或 OOM，正式实验改用单卡 A800/A100 80 GB；若 AutoDL 有价格合适的 L40 48 GB，也可作为中间选择。B0 与 P1 的精度和速度对比必须在**同型号单卡**上重跑，不能跨卡比较。AutoDL 官网当前展示 RTX 4090 24 GB ¥1.88/小时、A800 80 GB ¥5.59/小时、RTX 5090 32 GB ¥2.78/小时，实际价格/库存以租用页面为准：[AutoDL 价格与卡型](https://www.autodl.com/home)。Pointelligence 的 FCGF KITTI 复现文档写的最低 24 GB 只适用于其 FCGF 实验，不能保证集成 LCR-Net 的完整训练也装得下。

首选 **1 GPU、至少 8 核 CPU/32 GB 内存，最好 16 核/64 GB**；预处理和加载多帧 KITTI 数据比较吃 CPU/内存。KITTI 单独实验建议数据盘至少 200 GB，以容纳约 80 GB 原始 Velodyne、下载压缩包、处理后的点云、pair 清单及模型输出；做 KITTI-360、Apollo、Ford、MulRan 全套时再按实际数据量扩容。系统盘建议 60 GB 以上，以容纳 CUDA/PyTorch、编译缓存和 conda 环境。AutoDL 默认系统盘一般 30 GB，数据盘在 `/root/autodl-tmp` 且可扩容；创建实例时确认主机可扩容量。[AutoDL 磁盘说明](https://www.autodl.com/docs/env/)

**暂不选 5090 做第一台机器。** 它的 Blackwell `sm_120` 需要 CUDA 12.8 及相应 PyTorch 构建；Pointelligence 仓库当前明确给出 PyTorch 2.6/CUDA 12.4 组合，不能直接用于 5090。先在 4090（`sm_89`）或 A800/A100（Ampere）把两仓库编译和数值测试跑通，再考虑迁移并重新编译 CUDA 扩展。[PyTorch 对 `sm_120` 的说明](https://github.com/pytorch/pytorch/issues/159207)、[Pointelligence 环境文档](https://github.com/robbyant-research/pointelligence/blob/main/docs/reproduction/01_environment.md)

**推荐部署顺序：**

1. 选择 Ubuntu 22.04、带 **CUDA 12.4 开发工具链（含 `nvcc`）**的镜像，建立 Python 3.10 环境；安装 PyTorch 2.6.0 的 cu124 轮子。Pointelligence 以 PyTorch 2.6 为主要环境，LCR-Net README 还只列出到 2.4.1，因此集成后必须做完整 smoke test。创建后先运行 `nvidia-smi`、`nvcc --version` 和 `python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"`。官方安装组合见 [PyTorch 版本表](https://pytorch.org/get-started/previous-versions/)。
2. 将两个仓库和 Pointelligence 子模块完整放到数据盘的项目目录。安装 Python 依赖；在 LCR-Net 目录执行 README 所示 `python setup.py build develop` 生成 `utils.ext`，在 Pointelligence 的 `extensions/` 目录执行 `pip install --no-build-isolation -e .` 生成 `sparse_engines_cuda`。将两个仓库根目录加入 `PYTHONPATH`。Pointelligence 当前仓库**根目录没有 `setup.py`**，其旧复现文档的根目录 `pip install -e .` 不适用于此提交，应以当前 README 的 `extensions/` 安装步骤为准。
3. 若 CUDA 扩展编译失败，先查 `nvcc`、PyTorch CUDA 版本、主机驱动和 `TORCH_CUDA_ARCH_LIST`；4090 用 8.9，A800/A100 用 8.0。编译时 CPU 内存不足可设 `MAX_JOBS=4`。LCR-Net 的 `cpp_wrappers/compile_wrappers.sh` 末尾引用了不存在的 `nms/` 目录，不应把该脚本当成完整安装验证；先确保实际运行所需的 `utils.ext` 和 Pointelligence 扩展能导入。
4. 先做 Pointelligence 卷积单测，再跑 LCR-Net 原模型一对扫描的前向；完成适配器后用真实 KITTI 配对点云做 B0/P1 的前向、反向和峰值显存检查。只有这一步稳定后才上传全量数据和开始长训练。记录 `nvidia-smi`、`torch.cuda.max_memory_allocated()`、输入点数和耗时。
5. 数据、特征缓存、日志与 checkpoints 放数据盘；代码与环境保存版本清单。AutoDL 保存镜像只保存系统盘，数据盘不会包含在镜像里；数据盘也不保证冗余，因此每个关键 checkpoint 和结果表应同步到本地或文件存储。[AutoDL 镜像说明](https://www.autodl.com/docs/image/)、[数据盘与备份说明](https://www.autodl.com/docs/instance_data/)。不用 GPU 时及时关机，关机后卡不预留，重新开机可能需等待空闲卡。[AutoDL 计费说明](https://www.autodl.com/docs/price/)
