# Experiment records / 实验记录

[Jetson overview / 板端概览](closure/overview.md) · [Q4 vs Q8 / 量化对照](closure/8bit.md) · [Q4 payback / 回本估算](closure/4bit.md) · [All runs / 实验总表](closure/README.md)

`precision.csv` contains the 30 configurations used for the paper’s Q4/Q8 comparison. `metrics.csv` includes earlier Q8 runs and workstation baselines. The two tables overlap. The `predictions` and `source` columns point to logs relative to the repository root.

`precision.csv` 收录论文量化对照的 30 组配置。`metrics.csv` 还保留了早期 Q8 结果和工作站基线，两张表有重叠。`predictions` 和 `source` 列给出逐题日志相对仓库根目录的路径。

| Study / 实验 | Files / 文件 |
|---|---|
| Precision / 量化 | [30 configurations / 30 组指标](closure/precision.csv) · [14 confirmation runs / 14 组条件确认](closure/precision_condition.csv) · [Q8 logs / 8-bit 原始记录](jetson-q8/) |
| Original runs / 原批次 | [Metrics / 主表](closure/metrics.csv) · [Paired intervals / 同平台配对区间](closure/paired.csv) |
| Energy / 能耗 | [By task / 各配置 × 4 类](closure/by_task.csv) · [Matched traces / 相同轨迹的 4/8 位对照](closure/matched_precision.csv) |
| Conditional calls / 条件调用 | [Generalization / 按测试集区分的成绩](closure/generalization.csv) · [Paired intervals / 条件集配对区间](closure/conditional_paired.csv) · [Errors / 错误分类](closure/errors.csv) · [1.7B Branch Q8 / 1.7B E3 Q8 错题](closure/failures.csv) |
| Repeats and live trials / 复测与现场 | [Rounds / 逐轮](closure/rounds.csv) · [Variation / 波动](closure/spread.csv) · [Live trials / 现场](closure/live.csv) |
| Cache and hardware / 缓存与硬件 | [Cache / 缓存对照](closure/cache.csv) · [Temperature and memory / 板端温度和内存](closure/thermal.csv) |
| Training / 训练 | [GPU energy / 训练清单](closure/training.csv) |
| Additional sizes / 追加尺寸 | [Design / 设计](sizes-v1/design.md) · [Manifest / 冻结配置](sizes-v1/freeze.json) · [Training / 训练](sizes-v1/training/) · [Test / 主测](sizes-v1/test/) · [Pairs / 条件确认](sizes-v1/confirmation/) · [Repeats / 复测](sizes-v1/repeat/) · [Live / 现场](sizes-v1/live/) · [Cache / 缓存](sizes-v1/cache/) · [Thermals / 温度和内存](sizes-v1/thermal/) · [Checksums / 模型哈希](sizes-v1/checksums/) |
| 1.7B / 早期盲测 | [Balanced LoRA / E4 专项](e4/README.md) · [First blind set / 首次盲测和现场记录](closure/supplement.md) |
| Branch studies / 分支实验 | [0.6B ablation / 0.6B 消融](conditional-F95MKzQx/) · [Branch and quantization / E3 和量化](follow-80G4wjLA/) · [Calibration / 校准](frigg-imatrix-06/) · [External control / 外部对照](flash-conditional/) |
| Baselines / 基线 | [Jetson](orin-weighted-v6/) · [Frigg 0.6B](n12-v7-06bmlHU0hrz/) · [Frigg 1.7B](n12-weighted-17b8nkWam7F/) · [Frigg 4B](n12-weighted-4bB6mqWuig/) |
| Earlier studies / 历史实验 | [Prompts / 提示词](../docs/reports/PROMPT_RESEARCH.md) · [Cache / 缓存](../docs/reports/PROMPT_CACHE.md) · [Metrics / 早期指标](../docs/reports/MAIN_METRICS.md) |

Run IDs match the archived logs. Model weights are stored separately. `./n12 verify-report` checks the tables offline; `./n12 report` regenerates them.

目录名沿用实验编号。权重另行保存。`./n12 verify-report` 离线核验统计表，`./n12 report` 重新写入统计表。
