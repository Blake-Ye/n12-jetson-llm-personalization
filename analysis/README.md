# Offline analysis / 离线复算

[Results / 实验记录](../results/README.md) · [Paper / 论文](../report/README.md)

From the repository root, `./n12 verify-report` computes the expected files in memory and compares them byte for byte with the archive. `./n12 report` writes the files. Neither command starts a model.

在仓库根目录运行 `./n12 verify-report`，在内存中复算并逐字节比对归档文件。`./n12 report` 写入复算结果。两条命令均无需启动模型。

| Table / 表 | English | 中文 |
|---|---|---|
| [precision.csv](../results/closure/precision.csv) | 30 Jetson runs, 400 cases each. | 30 组板端主测，每组 400 题。 |
| [precision_delta.csv](../results/closure/precision_delta.csv) | Q8 minus Q4, paired by scenario group. | 按场景组配对，差值为 Q8 减 Q4。 |
| [by_task.csv](../results/closure/by_task.csv) | Four sets of 100 cases for each original board run. | 原批次板端结果按四种题型拆分，每类 100 题。 |
| [matched_precision.csv](../results/closure/matched_precision.csv) | Post hoc subset with matching responses and observations at every turn. | 各轮回答及工具观测均一致的事后子集，不能代表全部请求。 |

## Files / 文件索引

### `analysis/`

| File / 文件 | English | 中文 |
|---|---|---|
| [experiment_index.py](experiment_index.py) | Align cases, resample paired groups and build or check report tables. | 对齐逐题记录、配对重采样，生成或只读核验统计表。 |
| [precision_study.py](precision_study.py) | Compare 30 quantization runs, 14 confirmation runs and hardware readings. | 汇总 30 组量化主测、14 组条件确认与硬件遥测。 |
| [energy_analysis.py](energy_analysis.py) | Compute energy by task and compare quantizations on matched traces. | 按题型计算能耗，对比相同轨迹下的精度差异，生成部署概览。 |
| [experiment_details.py](experiment_details.py) | Summarize training, generalization, valid live trials and errors. | 分析训练、泛化、现场有效次数及失败原因。 |
| [size_metrics.py](size_metrics.py) | Audit additional model sizes, repeat runs, thermals and cache behavior. | 核验追加尺寸、重复实验、温控与缓存记录。 |
| [weighted_report.py](weighted_report.py) | Replay baseline outputs and recompute energy and break-even counts. | 回放历史基线的模型输出，复算板端能耗和回本次数。 |
| [conditional_and_live_report.py](conditional_and_live_report.py) | Summarize conditional errors and live trials. | 汇总条件分支错误与现场实验结果。 |
| [balanced_lora_report.py](balanced_lora_report.py) | Compare Branch and Balanced training conditions and paired results. | 检查 Branch 和 Balanced 的训练条件并比较独立确认结果。 |

### `analysis/frigg/`

| File / 文件 | English | 中文 |
|---|---|---|
| [audit.py](frigg/audit.py) | Replay workstation outputs and check GPU energy integration. | 重放工作站保存的回答并复核 GPU 功率积分。 |
| [analyze_ablation.py](frigg/analyze_ablation.py) | Summarize prompt variants on the validation set. | 汇总各提示变体在验证集上的表现。 |
| [compare_staged.py](frigg/compare_staged.py) | Compare staged routing with direct diagnosis. | 比较分阶段路由和直接诊断的输出。 |
| [conditional_report.py](frigg/conditional_report.py) | Identify branching errors and quantization regressions. | 定位条件分支错误与量化退化。 |
| [main_metrics.py](frigg/main_metrics.py) | Recompute the original workstation baselines. | 计算早期工作站基线指标。 |
| [weighted_metrics.py](frigg/weighted_metrics.py) | Compare Standard LoRA with prompt baselines. | 比较标准加权 LoRA 与提示基线。 |
| [metrics_notes.md](frigg/metrics_notes.md) | Definitions and scope of the historical metrics. | 解释历史指标的定义和统计范围。 |
