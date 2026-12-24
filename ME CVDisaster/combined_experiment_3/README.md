# Combined Experiment 3

[BENCHMARK.md](BENCHMARK.md) 定义任务、实验三网络设计、第 5 节的四项误差分析指标和第 6 节的公平比较规则。模型开发以内部验证集实际检索的 Joint Accuracy 为首要目标。

[FUSION_PLAN.md](FUSION_PLAN.md) 说明真实配对联合损失、局部匹配信息传递、梯度冲突处理、开发配置与验收条件。

## 复核结果

在本目录执行命令。DATA 指向 CVIAN 根目录，NEW 和 DIRECT 分别指向同一训练种子的实验三和原作者直接串联组输出目录。

```bash
python benchmark.py "$DATA/val_60.csv" "$NEW/retrieved.csv" --positions "$DATA/02_Position/CVIAN_position.geojson"
python impact.py "$DATA/val_60.csv" "$NEW" --baseline "$DIRECT"
python impact.py "$DATA/val_60.csv" ../combined_experiment_1/results/4308780/predictions.csv
python -m unittest -v
```

每个完整目录包含 retrieved.csv、paired.csv 和 shuffled_42.csv 至 shuffled_51.csv。每行提供 sample_id、satellite_id、damage，分别代表查询 ID、实际输入 EST 的卫星 ID 和预测等级。另存 p0、p1、p2。评分程序按 ID 匹配，比例取 0 到 1，名称以 _pp 结尾的差值以百分点表示。

## 联合训练

[model.py](model.py) 和 [train.py](train.py) 在同一组中启用 GEO 全局检索、前 20 名局部匹配、EST 街景参与前五名重排、可信度和空间提示、卫星全图及中心放大、联合损失和分组梯度投影。GEO 从 CVUSA 初始化，EST 两个编码器从 ImageNet 初始化，其余模块新建。所有参数参与优化。EST 使用 torchvision 的 ConvNeXt-Tiny，采用 PyTorch 实现注意力和 FiLM。框架、外部权重和插值实现的差异需要随结果报告。

```bash
python run.py --mode check --data "$DATA" --cvusa "$CVUSA" --weights "$WEIGHTS" --output "$OUTPUT"
```

CVUSA 指向 weights_e40_98.6830.pth，WEIGHTS 指向 convnext_tiny-983f1562.pth。OUTPUT 指向新目录。使用 `python verify_inputs.py "$DATA"` 核对图片传输和归一化。check 从开发训练名单取 21 对图片，每轮选择两个查询。gpu-check 使用 64 对图片，每轮执行一个完整批次。两种检查均完成两轮更新后重新加载参数，在同一批图片上执行十二种输入条件检查。check.json 仅用于检查程序。

Slurm 申请两张 GPU，两卡共享一个加载子进程。训练和评测均使用 num_workers=1、prefetch_factor=1，关闭常驻子进程和锁页内存。图片以 uint8 传输，两个编码器按批次分配到两张卡上，主卡汇集特征后执行完整检索。图库特征存放在主机内存。GPU 运行要求恰好两张可见 GPU。

每轮结束保存 latest.pth，保留上一轮 previous.pth。恢复同一次训练时使用相同参数，另指定新输出目录并增加 `--resume "$OLD/latest.pth"`。若已达到预定轮次，只执行评测。源码指纹或设备数量不同会终止恢复。dev 只评价第 30 轮，best.pth 与 final.pth 指向同一份权重。

在超算仓库根目录提交。双卡检查成功后启动 dev，按序列划分为 2061 对训练和 411 对验证。两个作业独立初始化。final 在配置选定后使用全部 2472 对重新训练，评价 1649 对公开样本。训练结果见 result.json，三级候选排序见 ranking.csv。

```bash
script="ME CVDisaster/combined_experiment_3/run.sbatch"
rev=$(git rev-parse HEAD)
probe=$(sbatch --parsable --time=00:45:00 --job-name=joint3check "$script" "$PWD" "$rev" --mode gpu-check)
sbatch --dependency=afterok:"$probe" --kill-on-invalid-dep=yes "$script" "$PWD" "$rev" --mode dev --seed 42
```
