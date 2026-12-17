# 完整卫星图与四个重叠窗口

## 目标和输入

在 4775656 完整区域引导模型基础上，读取与当前街景有关的局部空间信息。重点检查 Severe→Moderate 和 Moderate→Minor 错误，以留出 accuracy 判断整体收益。该候选尚无完整训练成绩。

原始 PNG 解码后、整张图 resize 前，截取左上、右上、左下、右下四个窗口。窗口宽高分别取原图的 5/8，整数向下取整，右侧和下侧窗口贴原图边缘。512×512 原图得到四个 320×320 窗口，起点为 (0,0)、(0,192)、(192,0)、(192,192)，相邻窗口重叠 128 像素。完整图与各窗口分别 resize 为 512×512，街景为 512×1024。

四个窗口覆盖整张图，重叠区域缓解边界切断建筑和邻近环境的问题。此选择基于当前样本与计算成本，尚未证明其优于其他窗口数量。已检查三个原始卫星文件都是 512×512，局部放大不会产生原图没有的细节，全数据集原始尺寸仍需统计。

## 网络

街景使用独立 ConvNeXt-Tiny，完整卫星图和四个窗口共享另一个 ConvNeXt-Tiny 和 256 维投影。全部编码器参与训练。

完整图通过 cross-attention 读取和受限 FiLM 调整街景，该路径沿用 4775656，没有几何对应监督。每个窗口保留完整空间特征，正式尺寸下各有 16×16 个位置，合计 1024 个局部 token。位置特征由原图归一化坐标经 Dense 投影得到，同一原图位置具有相同坐标。重叠区域仍可能重复影响注意力，坐标不能保证消除重复。

街景与完整卫星图的汇总特征共同生成 Query，使用两头注意力读取全部局部位置。读取权重随当前目标变化。另一个 sigmoid 门依据街景、完整图和读取结果生成 0 到 1 的局部使用强度。卫星融合特征等于完整图特征加上使用强度乘以局部投影特征。该强度可接近零。门的初始截距为 -2，实际初始输出同时受输入和参数影响。局部 token 和读取结果使用 LayerNormalization。

最终连接街景、卫星融合特征及两者乘积，使用 Dense 256 GELU 和原形式的分类器。保留 1.3 CE 加 0.2 ordinal，卫星辅助 CE 权重为 0.1。辅助分类只使用完整图和四窗空间特征均值，不依赖街景条件。

卫星共编码五次。所有窗口都计算后再融合，没有减少编码次数或学习裁剪边界。正式 batch 显存和速度仍需 GPU 实测。

## 配置、消融与评价

候选配置为 `patch_config.json`。使用 `train.py --config patch_config.json --manifest ... --output ... --gpus 2` 训练。默认 `config.json` 仍是 4775656 模型。

`patch_pooling=gated` 使用条件空间注意力，`uniform` 使用相同位置 token 的均值，仍保留局部使用强度机制。两者的汇总模块参数量不同，需要报告。与 4775656 比较整体改进，并通过相同窗口的汇总比较检查读取机制。固定模型把局部强度置零只能检查依赖，不能替代独立训练消融。

原复现划分 seed 626、2472/1649 名单、SGD、batch 12、200 epoch、学习率计划及最佳留出 accuracy 选择流程保持一致。在相同留出部分选择权重并报告，需要披露多次方案选择的影响。全部窗口始终属于原目标。

CSV 保存 `patch_weight_0` 至 `patch_weight_3` 和 `local_strength`。窗口权重为内部空间注意力总和，按左上、右上、左下、右下排序。完整空间权重可读取 `patch_gate` 第四个输出。错配时完整图与全部窗口同步错配。权重没有损伤定位真值含义。

## 研究依据

[Attention-based Deep Multiple Instance Learning](https://arxiv.org/abs/1802.04712)及其[作者实现](https://raw.githubusercontent.com/AMLab-Amsterdam/AttentionDeepMIL/master/model.py)提供可学习实例汇总的研究背景。当前使用条件 cross-attention 和独立使用强度，没有复制作者代码。

[Learning to Zoom](https://www.ecva.net/papers/eccv_2018/papers_ECCV/html/Adria_Recasens_Learning_to_Zoom_ECCV_2018_paper.php)研究任务相关图像采样。当前窗口边界固定，学习信息读取和使用强度。这些研究不能作为 EST 提升的直接证据。

## 本地检查

2026-12-17 共 11 项检查通过，耗时 41.98 秒。包含真实窗口像素、128 像素重叠、条件空间读取、强度范围及参数更新、全部窗口梯度、实际 SGD 训练、权重保存读取、同步错配，以及原有数据和历史逐目标比较检查。

训练检查使用 64×64 输入，不能代替正式分辨率训练或双 GPU 显存检查。

## GPU 提交记录

2026-12-17 22:44:18 提交作业 5179585，分区 a100x4，账户 wanyi，两张 GPU。初次查询为 PENDING，原因为 Priority。任务只训练 gated 四窗模型，共 200 epoch，随后自动评价，并与 4775656 global 结果逐目标比较。

脚本为 `scripts/overlap_gpu.sbatch`。源码快照为实验目录下 `.local-cache/overlap-source-20261217-224212`，上传后的全部文件指纹校验通过。SHA256SUMS 指纹为 `d7240ef31ccd0449e54b333a8010c7baac1651d216ca475e878b181a496324e3`。输出目录为 `.local-cache/overlap-5179585`，日志为 `.local-cache/est-overlap4-5179585.log`。现有环境和其他项目保持原状。

CUDA 编译依赖使用 `/software/nvidia/cuda/11.6`，已确认 libdevice 文件存在。当前正式 batch 显存占用和训练速度仍待作业启动后测量。
