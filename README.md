# N12 · 六工具诊断实验

**[实验总表](results/closure/README.md)** 汇总 Qwen3 在 Jetson Orin Nano 和 Frigg 工作站上的诊断结果，包含成功率、延迟、能耗、条件泛化和现场复测。引用数据时请同时注明平台和测试集。

|要做什么|从这里开始|
|---|---|
|查主表与逐题记录|[主表 CSV](results/closure/metrics.csv) · [原始数据与运行目录](results/README.md)|
|看泛化与失败原因|[补充实验](results/closure/supplement.md) · [E4 专项复核](results/e4/README.md)|
|复现或核对实验|[环境、命令与评分规则](docs/reproduction.md) · [v6 数据清单](references/llm-tool-use-ft/data/v6/manifest.json)|
|部署到 Jetson|[Orin 部署与验收](orin/README.md) · [诊断 Agent 子模块](Jetson/)|

在仓库根目录运行 `./n12 verify-report` 可只读核验总表。运行 `./n12 report` 可从本地日志重新生成总表和 CSV。

## 历史专题

下列报告保留各次实验的模型、数据集和测量范围。

|主题|报告|
|---|---|
|板端性能与能耗|[跨平台逐项比较](docs/reports/N12_COMPARISON.md) · [配套 CSV](results/n12-comparison/) · [Jetson 九组实测与回本](docs/reports/ORIN_WEIGHTED.md)|
|训练与量化|[加权 LoRA](docs/reports/WEIGHTED_LORA.md) · [条件调用退化与消融](docs/reports/CONDITIONAL.md) · [E3 泛化与复测](docs/reports/E3_RESULTS.md) · [0.6B 量化校准](docs/reports/IMATRIX_06.md)|
|部署与缓存|[板端验证计划](docs/reports/JETSON_VALIDATION.md) · [Prompt 修订与缓存实测](docs/reports/PROMPT_CACHE.md)|
|提示词实验|[七项指标表](docs/reports/MAIN_METRICS.md) · [v6 对照](docs/reports/RESULTS.md) · [验证集消融](docs/reports/ABLATION.md) · [论文方法实测](docs/reports/PAPER_RESULTS.md)|
|文献与方法|[Prompt 工程与工具调用](docs/reports/PROMPT_RESEARCH.md) · [Qwen3 提示敏感性](docs/reports/QWEN_RESEARCH.md)|
