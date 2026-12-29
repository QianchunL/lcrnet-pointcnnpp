# lcrnet-pointcnnpp

毕业设计项目：LCR-Net 基线复现与 PointCNN++ 点云编码器接入。

当前工作从[阶段一：原版 LCR-Net 跑通与 mini KITTI 验证](阶段一_LCR-Net基线复现_README.md)开始。后续实验设计见[完整实验方案](LCR-Net_PointCNN++完整实验方案.md)。服务器存储迁移与 FP32 特征缓存方案见[存储规划与迁移](存储规划与迁移_README.md)。

代码以 `LCR-Net`、`pointelligence` 子模块管理；数据集、官方权重及训练检查点单独存储。阶段一在服务器上先运行 `git submodule update --init LCR-Net`。
