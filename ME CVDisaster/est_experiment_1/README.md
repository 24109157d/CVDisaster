# EST 实验

主模型为两个独立的 GCViT-Tiny 编码器。街景特征与卫星特征直接连接，经过 Dense(64, LeakyReLU)、Dropout(0.2)、Dense(3, softmax) 输出损伤类别。全部编码层参与训练。

## 模型与训练

采用原复现的官方 ImageNet 权重、街景 512×1024、卫星 512×512、原始 0—255 输入、普通交叉熵、SGD、batch size 12、200 epoch 预算。学习率从 0.001 在 10 个更新步骤内增加至 0.01，随后按照 cosine 下降。数据顺序固定。

保留的数据与评价功能：

- 原复现 seed 626 的 2472/1649 训练与测试名单，检查文件 SHA256。
- 从训练部分按 Sequence 留出 501 个验证目标；1971 个目标训练并选择 epoch，再使用 2472 个目标重训相同 epoch 数。
- 完整保存权重、SGD 更新次数、运行配置和源码指纹，支持恢复中断训练。
- 独立训练 `full`、`ground`、`satellite`；记录逐目标预测、混淆矩阵、Macro-F1、accuracy。
- 对固定双视角权重执行正确配对、卫星打乱、零输入及两种随机输入检查；按 Sequence 或空间分组计算差值区间。

原复现使用测试集 accuracy 选择权重。这里使用独立验证集选择轮次，因此训练及模型选择过程存在明确差异，完整训练结果需要重新测量。

## 文件

- `config.json`：主实验配置。
- `models.py`、`dataset.py`、`train.py`、`training.py`：模型、输入与训练。
- `prepare.py`：固定名单与分组。
- `evaluate.py`、`conditions.py`、`analysis.py`：预测与统计。
- `probe.py`：编码器 CPU 对照。
- `verify_model.py`、`tests/`：真实数据运行检查与统计检查。
- `scripts/probe_cpu.sbatch`：8 CPU、24 GB、4 小时的独立作业。

历史方案、脚本与文档保存在 `.local-cache/retained-20261129-baseline/`。原始日志、结果和检查点保持可读取。该目录被 Git 忽略，等待人工决定是否永久删除。

## 运行

正式训练与评价仅在 Slurm 计算节点执行，使用现有 `cvdisaster_est` 环境。以下命令在本目录执行；`MANIFEST`、`OUTPUT` 指向已核实的数据名单及全新输出目录。

```bash
python train.py --manifest "$MANIFEST" --output "$OUTPUT/full-select" --variant full --stage select --gpus 2
python train.py --manifest "$MANIFEST" --output "$OUTPUT/full-refit" --variant full --stage refit --selection-run "$OUTPUT/full-select" --gpus 2
python evaluate.py --manifest "$MANIFEST" --run "$OUTPUT/full-refit" --output "$OUTPUT/full-evaluation" --gpus 2
```

街景和卫星单视角使用相同命令及独立目录，分别设置 `--variant ground`、`--variant satellite`。恢复训练时，保持原配置及阶段，使用全新 `--output`，通过 `--resume-from` 指定原训练目录。

`analysis.py --run-index runs.json --output "$OUTPUT/statistics"` 读取键为 `full`、`ground`、`satellite` 的 JSON，各值为对应 `predictions.csv` 路径列表。替换卫星实验与独立训练消融分别报告，不能互相代替。

## CPU 编码器对照

`probe.py` 从训练和独立验证名单中分别按类别抽取 90、60 个目标。全部编码器使用相同目标、224×448 街景和 224×224 卫星。比较 `gcvit_raw`、`gcvit_imagenet`、`convnext_imagenet` 三种条件。训练集内部按 Sequence 执行三折选择线性分类器的正则强度。评价街景、卫星和连接特征，并执行五次卫星打乱。

这项检查测量小样本下预训练特征的可用程度，不能证明完整微调后的网络排名。主实验保持 GCViT-Tiny。

脚本使用指定 Git 提交的独立源码目录；不安装依赖、不修改共享环境、不申请 GPU。提交格式为 `sbatch scripts/probe_cpu.sbatch <完整提交号>`。
