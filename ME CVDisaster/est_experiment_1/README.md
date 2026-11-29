# EST experiment 1

## 模型与输入

模型使用 ConvNeXt-Tiny，结构标识为 `multiscale_satread_v4`，训练目标标识为 `multiscale_protection_v3`。完整模型输入当前街景 512×1024 和正确配对卫星 512×512，输出 Minor、Moderate、Severe 概率。`full` 与独立街景对照 `no_satellite` 分别训练，训练种子为 626。

街景和卫星各自拥有一个 ImageNet 编码器，各执行一次图像编码。模型读取 EST 输入产生的特征。

1. 街景 Stage 4 全局平均特征形成主路径。Stage 2、3、4 分别投影到 128 维并执行 gated attention pooling，连接后作为可学习的增量；合成 256 维目标特征和 Base 预测。
2. 卫星使用 Stage 3 的 32×32 个区域和 Stage 4 池化后的 8×8 个区域，共 1,088 个 Tokens。街景目标向量通过单个 Query 读取卫星区域，使用两个 Heads，每个 Head 64 维，输出 256 维条件证据。
3. 条件证据产生 ContextAux 预测。街景、条件证据及逐通道乘积产生分类修正：`z_final = z_base + g * 2*tanh(delta)`。逐类别门控使用停止梯度的预测熵、概率分歧、证据置信度和视觉特征；第 2—5 轮逐渐释放。
4. Moderate 类别损失权重为 1.25；有序累计概率损失、Moderate 概率保护和验证候选约束共同参与训练及模型选择。
5. 卫星 Stage 3 与 Stage 4 的 Tokens 分别使用 gated attention pooling，连接两个尺度的摘要后投影并执行 LayerNorm，产生 SatelliteAux 预测；同一摘要与区域读取结果相加并归一化，作为条件证据。SatelliteAux 的输入独立于街景，监督权重为 0.5。

## 训练与数据

- 读取复现 EST 作业 4087311 的 seed=626 固定清单，保持 2,472 个训练目标、1,649 个测试目标的内容及顺序。训练集合内部按 Sequence 和 seed=626 划分为 1,971/501。
- SGD，momentum=0，学习率 0.01，起点 0.001，预热 10 steps，200 epochs cosine 调度。有效 batch size=12，默认每设备 microbatch=2。
- 街景训练 Stage 2—4，编码器梯度乘以 0.1；卫星训练 Stage 4，编码器梯度乘以 0.03。Stem 和此前阶段冻结。融合层使用完整梯度。
- 可训练 kernel 使用 `0.5*1e-4*sum(kernel²)`，分类层 Dropout=0.2。训练街景与卫星分别以 0.5 概率水平翻转，亮度变化为 ±0.05×255，对比度为 [0.9,1.1]；验证和测试只使用固定 resize 和模型内预处理。
- 每轮的数据顺序和增强由 seed、目标 ID、轮次确定。完整轮次恢复能够重新生成相同数据流；Dropout 随机状态没有保存，因此续训不保证逐位相同。
- 完整模型损失为 `WCE(Final)+0.5 WCE(Base)+0.2 WOrdinalCDF(Final)+0.1 WCE(ContextAux)+0.5 WCE(SatelliteAux)+Protection+L2`，类别权重 `[1,1.25,1]`，有序分界权重 `[1,1]`，保护容忍量 0.02。独立街景模型保留相同街景编码器、分类器及对应损失，Base 与 Final 相同。
- 选择阶段最多 200 epochs，patience=20。候选轮次的验证 Moderate recall 和 F1 均须达到同轮 Base，然后按 Final accuracy 选择。完整训练集合从 ImageNet 初始化重训选定轮数。选择与重训属于同一个模型设定。
- 默认 float32。mixed_float16 需明确配置，固定 loss scale=128。

## 评价

固定同一 checkpoint，执行正确卫星、五份错误卫星、五份均匀噪声、五份 Gaussian Noise 和全零卫星，共 17 个条件。替换随机种子用于评价，训练种子始终为 626。

报告 OA、Macro-F1、各类别 precision/recall/F1、混淆矩阵、NLL，以及 Base→Final 的 Nfixed、Ncorrupted、delta_N。按 Sequence 分组计算差值区间、置换检验和 Holm 校正。Base 属于联合训练的内部预测，ContextAux 属于目标条件预测，两者均不能替代独立训练的单视角实验。

`no_satellite` 只读取街景图片，分别执行验证选择、重训与一次测试；统计流程报告完整模型相对该独立模型的 accuracy 与 Macro-F1 差值及区间。SatelliteAux 仍参与联合训练，其分支指标用于诊断。研究依据与预设检查见 `docs/卫星贡献研究.md`。

原方法的公平比较需要相同目标集合、预训练来源、输入尺寸、训练预算与 epoch 选择规则。历史测试集合已经参与错误分析，这一事实应随结果报告。当前结构的精度和耗时需要正式训练测量。

## 文件与运行

- `models.py`：多阶段编码、区域读取、分类、损失和学习率。
- `frozen_feature_probe.py`：使用固定 ImageNet 特征、训练集合内部的 Sequence 分组交叉验证及独立验证集合，检查卫星信息和联合特征的增益。
- `dataset.py`、`prepare.py`、`conditions.py`：固定目标清单、图像增强和卫星替换。
- `training.py`、`train.py`、`pipeline.py`：梯度累计、验证选择、重训、恢复、评价与统计。
- `evaluate.py`、`analysis.py`：逐目标预测与配对统计。
- `validation_cases.py`、`verify_model.py`、`tests/`：真实数据验证。
- `docs/改进方案.md`：方法依据和参数说明；`docs/本机检查记录.md`：验证范围；`docs/运行说明.md`：执行方式。
- `scripts/submit.sh`、`scripts/run.sbatch`：经用户授权后提交唯一 GPU 作业，在同一作业内完成检查、训练、评价和统计。
- `scripts/probe_cpu.sbatch`：在超算 CPU 节点执行固定特征信息检查，使用已有数据清单和独立输出目录。
- `.local-cache/`：本机依赖、真实测试图片、历史结果及编辑前文件，已由 Git 忽略。既有 checkpoint 和历史产物保留。

当前执行固定特征的超算 CPU 检查，GPU 训练等待 CPU 结果和集中方案审查后提交。
