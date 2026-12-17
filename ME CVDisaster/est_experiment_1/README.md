# EST 实验

## 当前入口

四个重叠窗口候选使用独立 `patch_config.json`，方案、文献和检查范围见 [PATCH_EXPERIMENT.md](PATCH_EXPERIMENT.md)。`patch_model.py` 在原图缩小前裁剪，保留窗口内部空间特征，由街景与完整图共同读取，并学习局部使用强度。全部编码器参与训练。此候选尚无新的 accuracy，也未提交 GPU 作业。

当前默认配置在4490600双视角Base上使用完整卫星区域引导调制。输入为0—255像素，ConvNeXt内部使用ImageNet标准化。只有街景与卫星输入，两个编码器全部参与训练。方案、证据、消融入口与评价条件见 [GLOBAL_READER_EXPERIMENT.md](GLOBAL_READER_EXPERIMENT.md)。4490600结构及CPU消融背景见 [RESTORATION.md](RESTORATION.md)。

严格GCViT基准使用 `--config baseline_config.json`，保留作者0—255输入及原分类器。两个配置均通过 `train.py --stage author` 使用原2472/1649名单，在留出部分选择最佳权重并报告成绩；`evaluate.py`读取选定权重。正式入口不固定全局训练随机数。

真实图像前向、两个编码器及卫星调制梯度检查通过。CPU消融脚本为 `ablation_cpu.py`，提交脚本为 `scripts/ablation_cpu.sbatch`。

## 2026-11-29基准与实验记录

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

当前训练固定全局随机种子 626；原复现仅固定数据划分种子。固定全局种子用于重复运行，无法保证重现原运行的随机初始化结果。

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

正式训练与评价仅在 Slurm 计算节点执行，使用现有 `cvdisaster_est` 环境。`pyproj==3.6.1` 及其依赖 `certifi` 安装在作业独立目录，并通过 `PYTHONPATH` 使用；具体离线安装及文件指纹检查见 `scripts/probe_cpu.sbatch`。以下命令在本目录执行；`MANIFEST`、`OUTPUT` 指向已核实的数据名单及全新输出目录。

```bash
python train.py --manifest "$MANIFEST" --output "$OUTPUT/full-select" --variant full --stage select --gpus 2
python train.py --manifest "$MANIFEST" --output "$OUTPUT/full-refit" --variant full --stage refit --selection-run "$OUTPUT/full-select" --gpus 2
python evaluate.py --manifest "$MANIFEST" --run "$OUTPUT/full-refit" --output "$OUTPUT/full-evaluation" --gpus 2
```

街景和卫星单视角使用相同命令及独立目录，分别设置 `--variant ground`、`--variant satellite`。恢复训练时，保持原配置及阶段，使用全新 `--output`，通过 `--resume-from` 指定原训练目录。

`analysis.py --run-index runs.json --output "$OUTPUT/statistics"` 读取键为 `full`、`ground`、`satellite` 的 JSON，各值为对应 `predictions.csv` 路径列表。替换卫星实验与独立训练消融分别报告，不能互相代替。

## CPU 编码器对照

2026-11-29 的信息与融合检查见 [INFORMATION_STUDY.md](INFORMATION_STUDY.md)。CPU 作业 4702518 已正常完成，耗时 51 分 09 秒。固定特征上三个种子的直接连接与乘积交互平均 accuracy 分别为 66.20% 与 65.47%。小权重概率融合得到一次 65.47% → 66.67% 的正向结果，差值区间包含零；当前仍需验证收益稳定性。记录同时包含卫星区域、颜色、分辨率、地理坐标参照及附近卫星替换检查。

`probe.py` 从训练和独立验证名单中分别按类别抽取 90、60 个目标。全部编码器使用相同目标、224×448 街景和 224×224 卫星。比较 `gcvit_raw`、`gcvit_imagenet`、`convnext_imagenet` 三种条件。训练集内部按 Sequence 执行三折选择线性分类器的正则强度。评价街景、卫星和连接特征，并执行五次卫星打乱。

这项检查测量小样本下预训练特征的可用程度，不能证明完整微调后的网络排名。主实验保持 GCViT-Tiny。

脚本使用指定 Git 提交的独立源码目录和作业专用依赖目录。共享环境保持原样，资源申请仅包含 CPU 和内存。提交格式为 `sbatch scripts/probe_cpu.sbatch <完整提交号>`。

## 运行检查

2026-11-29，本地 20 项检查通过，覆盖真实数据名单、原分辨率图片输入、卫星替换、单视角输入及历史真实预测的统计计算；实验专用 Python 环境的依赖一致性检查通过。CPU 作业 4700363 的真实权重检查也已通过：独立编码器、原分类层、两个编码器参数更新、权重保存读取，以及权重与 SGD 更新次数恢复。该运行检查使用 224×448 街景、224×224 卫星和三个真实目标，不作为 accuracy 实验。记录保存在 `.local-cache/model-verification-4700363.json`。

## 实验结果的依据

4490600 的完整模型测试 accuracy 为 74.04%，4663308 为 68.89%。对应内部 `Base` 为 74.17% 与 69.13%。两次内部 `Base` 的结构及训练设置发生过变化；4490600 的 `Base` 已经使用卫星信息，因此这些数字无法单独确定街景编码器退化的原因。

4663308 的训练 accuracy 在 epoch 26 已达到约 99.39%，验证 accuracy 为 74.45%；epoch 46 的训练 accuracy 达到 100%，验证 accuracy 为 72.46%，验证 loss 从约 1.52 增至 2.37。它显示明显的泛化问题。该作业的卫星辅助分类在测试集全部预测 Moderate，最终输出相对内部 `Base` 纠正 3 个目标、增加 7 个错误。相对 4490600，完整模型在 Minor、Moderate、Severe 上正确数量分别变化 −90、+12、−7。这些是结果描述，具体结构、损失或训练设置的责任需要受控比较。

另一个采用原 GCViT 结构和 SGD、使用 seed 42 共用划分的 EST 作业 4308780，已经完成固定权重诊断 4372858：1649 个目标使用正确卫星时 accuracy 为 70.1637%，替换均匀噪声后为 69.9212%，只有 4 个预测类别改变。这支持该检查点主要依赖街景信息。它使用的划分与本目录 seed 626 不同，不能与本目录实验直接计算提升幅度。来源为 `../combined_experiment_1/results/4372858/result.json` 及逐目标预测。

4490600 在打乱卫星后出现约 7.22 个百分点的下降，但相对其独立训练的无卫星模型仅增加约 0.67 个百分点，95% 区间包含零；该历史无卫星模型还包含邻图。输入敏感程度与增加 accuracy 的有效贡献需要分别评价。

已完成的 CPU 作业 4675460 使用固定 ConvNeXt-Tiny 特征、1971 个训练目标和 501 个独立验证目标。街景、卫星、连接特征的验证 accuracy 分别为 65.47%、56.69%、63.67%；Macro-F1 分别为 0.6615、0.5612、0.6409。连接特征相对街景纠正 39 个目标、增加 48 个错误，accuracy 差值为 −1.80 个百分点，Sequence bootstrap 95% 区间为 [−5.25, 2.36] 个百分点。打乱卫星后连接模型为 59.88%。

这项实验显示卫星图像中存在可用于分类的相关信号，连接模型也会响应卫星配对变化；净收益尚未得到该实验支持。区域与标签的相关性仍可能贡献这些信号，不能直接解释为识别到具体损伤。原始结果位于超算 `/scratch/liuzeyu/heyinxi/runs/est-probe-cpu-4675460/result/result.json`，本地副本为 `.local-cache/probe-4675460-read.json`。

## 原论文的双视角收益

依据用户提供的 2025 年正式发表版本，第 10 页 Table 5、6：5:5 划分下街景 accuracy 为 69.47%，卫星为 57.43%，双视角为 71.18%，双视角相对街景增加 1.71 个百分点。Moderate recall 从 61.94% 增至 71.87%，F1 从 0.60 增至 0.65；Minor F1 从 0.75 变为 0.73，Severe F1 从 0.75 增至 0.78。收益在类别间分布不同。Table 7 的 6:4 双视角 accuracy 为 71.38%，不能与 5:5 单视角数字直接相减作为相同条件的增益。

论文将收益解释为两种视角的互补观察，案例讨论也指出街景提供主要损伤线索。论文没有提供卫星配对打乱、同等参数数量的双街景对照或多次训练差值区间，因此具体收益来源仍需要实验确定。GCViT 的 global query 属于每个图像编码器内部，原分类器没有跨视角空间读取模块。

标签依据街景损伤感知制定。论文第 11 页明确讨论时差：9 月 30 日卫星仍见积水，10 月 2 日街景中的积水已清理。卫星覆盖范围、目标可见性以及拍摄时间都可能影响互补性。只有在训练数据和逐目标评价中证实之后，才能归因于某个因素。

当前固定名单的 UTC 时间记录显示：4121 张街景的拍摄日期从 2022 年 9 月 29 日至 10 月 22 日，其中 3294 张（79.93%）集中于 10 月 20—22 日。按论文的卫星日期 9 月 30 日计算，这部分样本相隔 20—22 天。每张卫星切片的实际采集日期仍需来源记录验证，现阶段不能断言全部样本具有该时间差。现有 6:4 训练测试划分沿用原复现，未保证 Sequence 或地理区域互斥，相关性分析也需要考虑这一范围。

论文正文的训练设置为 AdamW、100 epoch；公开代码及本项目原复现使用 SGD、200 epoch。本目录采用用户要求的原复现设置。论文数字、原复现数字及本目录独立验证协议的数字需要分别标明。

## 直接连接与后续研究

直接连接后接非线性分类器，能够同时使用两种特征。当前证据不足以确定连接操作导致了较低 accuracy。复杂读取模块、额外损失和类别保护同时加入之后，参数、目标函数以及训练过程都会变化，无法从最终下降反推每项改动的作用。

多模态训练研究表明，模型容量增加以及两种模态不同的过拟合速度，可能让联合训练低于单模态表现。Gradient-Blending 依据泛化与过拟合行为调整各训练目标的权重。这为研究联合训练提供依据，不能作为 EST 已确诊的原因。[论文介绍](https://ai.meta.com/research/publications/what-makes-training-multi-modal-classification-networks-hard/)

OGM-GE 的官方实现保留直接连接，并根据两种模态的贡献调整梯度。其代码利用线性分类层计算每种模态的分数，并处理指定卷积参数。EST 使用 Dense64 与 LeakyReLU，编码器包含 Transformer 参数，应用时需要重新验证分数定义与参数覆盖范围。[官方训练代码](https://raw.githubusercontent.com/GeWu-Lab/OGM-GE_CVPR2022/main/main.py)、[官方连接代码](https://raw.githubusercontent.com/GeWu-Lab/OGM-GE_CVPR2022/main/models/fusion_modules.py)

研究围绕同一组 GCViT 编码器、固定数据名单和普通 CE 展开：独立训练单视角与双视角，记录各类纠正及新增错误；比较独立训练编码器和联合训练编码器的固定特征质量；测量正确卫星与打乱卫星的差异。若独立卫星特征具有互补能力，联合训练却损害这种能力，后续改动针对两种分支的训练平衡。若编码特征质量相近而连接没有利用互补性，再单独比较融合方法，保留相同编码器与训练预算。主模型当前仍采用原复现连接结构。
