# EST experiment 1

本目录对应作业 4775656，默认配置为其中的 global 改进组。模型、数据读取、训练和评价源码与实际提交快照逐文件核对 SHA256。

两个 ConvNeXt-Tiny 全部参与训练。完整卫星图与中心半边长裁剪共享卫星编码器。完整卫星图通过街景 Query 和 0.1 残差 FiLM 调整街景，两个卫星尺度仍参与最终分类。最终损失为 1.3 CE 加 0.2 ordinal，卫星辅助 CE 权重 0.1。

global 组 accuracy 为 76.17%，Macro-F1 为 0.7675，最佳 epoch 为 48。joint 参考组 accuracy 为 74.65%，Macro-F1 为 0.7540，最佳 epoch 为 24。两组均完成 200 epoch。单次训练结果不能确定结构收益可以稳定重复。

划分 seed 626，训练 2472 个目标，留出 1649 个目标。输入尺寸、SGD、batch 12、学习率计划与原复现一致，按全部留出 accuracy 选择最佳权重，再在同一部分报告。正式训练不固定全局随机数。

训练入口为 `train.py --manifest ... --output ... --gpus 2`，参考组增加 `--fusion-reader joint`。评价使用 `evaluate.py --manifest ... --run ... --output ... --gpus 2`。作者 GCViT 基准使用 `--config baseline_config.json`。提交脚本为 `scripts/global_reader_gpu.sbatch`。

## 作业 4775656 的原始记录

按 [逐图预测](results/4775656/predictions.csv) 的 `paired`、`condition_seed=42` 复算，正确 1256 / 1649，Accuracy 为 76.1674%，Macro-F1 为 0.767498。这里的 42 用于输入条件，数据划分仍用 626。

- [训练配置和权重指纹](results/4775656/training.json) 记录实际使用的七个核心源码文件指纹。
- [训练历史](results/4775656/history.csv) 的 epoch 从 0 编号，记录 47 对应第 48 轮。
- [完整评价](results/4775656/result.json) 包含正确配对和替换卫星输入时的分类结果。
- [与 joint 组的配对比较](results/4775656/comparison.json) 记录每类的纠正和新增错误。

原提交源码快照位于 `.local-cache/global-reader-source-20261202-142416`。原提交脚本会依次训练 global 和 joint。单独复现实验一改进组时使用默认配置和 `--fusion-reader global`。

本机[最佳权重](.local-cache/weights-4775656/selected.h5)的 SHA256 与训练记录一致。超算原件位于 `/scratch/liuzeyu/heyinxi/CVDisaster/ME CVDisaster/est_experiment_1/.local-cache/global-reader-4775656/global/selected.h5`。后续方案见 [EST Experiment 2](../est_experiment_2/README.md)。
