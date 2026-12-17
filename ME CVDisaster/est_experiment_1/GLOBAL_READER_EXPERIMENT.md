# 完整卫星区域引导的 EST 实验

## 研究目标与依据

提高原复现 2472/1649 划分上的留出 accuracy，并测量卫星带来的纠正数量与新增错误数量。

4490600 Base 的 accuracy 为 74.17%，Moderate recall 为 55.70%。596 个 Moderate 中有 175 个预测为 Minor、89 个预测为 Severe。原复现 4087311 的 accuracy 为 70.47%，Moderate recall 为 65.44%。4490600 的编码器、损失与选取 epoch 的流程均有变化，这些历史差值不能单独解释结构作用。新比较使用统一的作者评价流程。

CPU 作业 4728194 在冻结特征、180 个训练目标、120 个留出目标上比较三个初始化：共同读取两个尺度平均 accuracy 61.11%，只读取完整卫星区域 61.39%。后者三次范围 60.83%—61.67%，Macro-F1 从 0.6123 变为 0.6055，差值区间包含零。这个结果支持安排完整训练检验，尚不足以证明提高 accuracy。小权重概率融合在该次实验中没有稳定收益。

## 模型

保留 4490600 的两个 ConvNeXt-Tiny、双尺度卫星、256 维投影、位置特征、受限 FiLM、联合分类器及卫星辅助分类。街景与卫星编码器全部参与梯度更新，使用对应 ImageNet 权重初始化。完整卫星图与中心裁剪共享卫星编码器。

街景空间特征作为 Query，只从完整卫星图的空间特征读取调制信息。中心裁剪与完整卫星区域共同参与最终联合分类及卫星辅助分类。完整区域负责提供背景条件，中心裁剪保留局部分类信息。这是需要验证的分工假设。完整区域内部的读取仍由每张街景的 Query 决定。

默认 `config.json` 设置 `fusion_reader=global`。`joint` 恢复两个尺度共同读取，`none` 保留双尺度联合分类并关闭调制。全局与共同读取的参数数量相同；初始化时 FiLM 输出层为零，其他参数相同时预测相同。

保留损失 `1.3 × CE + 0.2 × ordinal`，卫星辅助 CE 权重 0.1。调制幅度 0.1 是特征残差系数；最终分类器同时直接接收卫星特征。最终预测没有固定的卫星概率融合比例。

## 公平比较条件

- 直接核查原复现的 2472 个训练目标与 1649 个留出目标，包括标签、图像配对及遍历顺序；重建原 CSV 后验证已知 SHA256。
- 街景 512×1024、卫星 512×512；外部使用原始 0—255 像素，只有 decode 与 resize。ConvNeXt 使用权重配套的内部标准化；GCViT 作者基准保留其原始输入方式。
- 全局 batch 12、200 epoch、SGD、初始学习率 0.01、预热学习率 0.001、预热 10 次更新、cosine 后续学习率。每个 epoch 206 次更新，总计 41200 次更新。
- 每个 epoch 使用全部 1649 个留出目标计算 accuracy。仅当 accuracy 严格提高时保存最佳权重，相同 accuracy 保留较早 epoch。最终报告相同留出部分的最佳权重成绩，标记 `author_holdout`。
- 626 用于划分；正式训练不固定全局训练随机数。预测 CSV 中 `training_seed=-1` 表示未指定训练种子，`split_seed=626` 单独记录。单次训练差值包含初始化和训练随机性。
- 编码器和损失是改进模型的明确差异。与 GCViT 比较衡量整体改进；`global` 与 `joint` 比较衡量读取范围的作用；独立 ConvNeXt 街景训练衡量加入卫星的净收益。

使用同一留出部分选择 epoch 与报告成绩遵循作者流程。该成绩包含模型选择的影响，多次在该部分选择方案也会增加选择影响；不将其描述为独立测试集泛化估计。

## 训练与消融入口

以下命令在分配了两张 GPU 的计算节点内执行。`MANIFEST` 使用已核查的清单目录，`RUN` 使用实验目录内的全新输出目录。

```bash
python train.py --manifest "$MANIFEST" --output "$RUN" --gpus 2 --fusion-reader global
python evaluate.py --manifest "$MANIFEST" --run "$RUN" --output "$RUN/evaluation" --gpus 2
```

相同配置的机制比较分别使用 `--fusion-reader joint`、`--fusion-reader none`，每项使用独立输出目录。独立街景使用 `--variant ground`，该模型只有街景输入，编码器和分类器均完整训练，最终分类损失保持相同。作者 GCViT 基准使用 `--config baseline_config.json --variant full`。

当前 GPU 提交安排只包含 global 与 joint 两组。`scripts/global_reader_gpu.sbatch` 使用一个 Slurm 作业、两张 GPU，依次训练与评价两组，每组 200 epoch，随后生成比较报告。脚本接收实验目录内 `global-reader-source-*` 源码快照路径，执行前验证 `SHA256SUMS`；输出和缓存均位于本实验 `.local-cache`，使用现有环境和已有依赖目录。

```bash
python compare_runs.py --reference "$REFERENCE/evaluation" --candidate "$RUN/evaluation" --output "$COMPARISON"
```

比较脚本核查作者评价流程、训练预算、名单指纹和逐目标标签。报告 accuracy、Macro-F1、完整混淆矩阵、各类别 recall，以及每类纠正和新增错误数量，并生成逐目标 CSV。按 Sequence 计算的区间描述固定预测的样本差异，不包含模型选择的不确定性。

评价同时报告卫星辅助分类结果；固定同一权重执行正确配对与五次随机错配等检查。卫星错配后的下降表示模型对配对信息敏感；独立街景对照用于检验实际净收益。

Moderate 的重点检查是 Moderate→Minor、Moderate→Severe 是否减少，同时核查 Minor→Moderate 和 Severe→Moderate 是否增加。最终仍以总 accuracy 判断提升。

## 本地运行检查

2026-12-01 使用现有隔离 Python 环境和真实图像完成检查：

- 真实图像执行两次完整梯度更新，街景编码器、卫星编码器和注意力 Query 参数均发生更新，损失有限。
- 独立街景模型执行实际训练；选定双视角权重保存后重新读取，预测一致。
- 正式 512×1024 街景和 512×512 卫星执行单个样本前向；街景包含 512 个 token，完整卫星读取包含 64 个 token。
- global 与 joint 按层名称复制相同初始权重，参数数量与初始预测一致；中心分支继续影响最终分类。
- 原复现目标顺序与标签校验通过；原始像素输入及卫星替换检查通过。
- 使用 4490600 真实 Base 与最终预测核验比较程序，正确得到纠正 2 个、新增错误 4 个。

上述共 15 项不同检查通过。尚未执行新的 200 epoch 训练，也未在两张 GPU 上验证正式 batch 的显存占用；新模型 accuracy 仍待完整训练测量。

## 2026-12-02 提交检查

2026-12-02 14:26:53 提交作业 4775656，名称 `est_global_joint`，账户 `wanyi`，分区 `a100x4`，两张 GPU。提交后查询状态为 `PENDING`，原因为 `Priority`。尚未开始训练，没有新验证指标。只依据本次新作业的状态检查 `AssocGrpNodeLimit`。

源码快照：`.local-cache/global-reader-source-20261202-142416`，上传后全部文件 SHA256 校验通过。SHA256SUMS 文件指纹为 `44b5d3718281f0eb278042dba2ff67c01824a1bf361d66ad08532a5da6d95114`。远端运行输出目录为实验目录下 `.local-cache/global-reader-4775656`，日志为 `.local-cache/est-global-joint-4775656.log`。作业按 global、joint 顺序训练、评价并生成比较报告。其他项目和已有作业保持原状。

GPU 提交脚本通过 Bash 语法检查。模型、真实图像训练、权重读写、原复现名单和评价统计共 15 项检查全部通过，耗时 133.62 秒。正式双 GPU 训练仍未执行。
