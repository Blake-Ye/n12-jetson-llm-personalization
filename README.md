# N12 · 六工具诊断实验

**[实验总表 · 两个平台、21 组结果、配对区间和复测波动](results/closure/README.md)**

[E4 单次 LoRA 补充对照 · 新条件确认集与原测试集回归](results/e4/README.md)（独立于下方 21 组主实验）

原 21 组实验统一取自[主数据表](results/closure/metrics.csv)。引用时保留平台、模型、精度、方法和单位。Frigg 计 GPU 能耗，Jetson 计 VDD_IN 整板能耗。Prompt 在本表指 Neither。运行 `./n12 report` 从本地日志生成，`./n12 verify-report` 校验源数据、总表和四份专题表的关键列。

<details>
<summary>专题报告和历史实验</summary>

[E3 条件泛化、量化与 Jetson 复测](E3_RESULTS.md) · [条件调用退化定位与 0.6B 训练消融](CONDITIONAL.md)

[全指标比较、运行时长与限时成功数](N12_COMPARISON.md) · [逐题对照和八份 CSV](results/n12-comparison/)

[Jetson 九组实测与能耗回本](ORIN_WEIGHTED.md) · [RTX PRO 6000 上 0.6B 的 imatrix 对照](IMATRIX_06.md)

[Qwen3 加权 LoRA 对比](WEIGHTED_LORA.md) · 0.6B、1.7B、4B 在同一套 v6 测试题上的成功率、耗时和 GPU 能耗。

[Prompt 修订与 Orin 缓存实测](PROMPT_CACHE.md) · [Orin 部署](orin/README.md) · [板端实验方案](JETSON_VALIDATION.md)

[验证集消融](ABLATION.md) · [30 组七项指标主表，含每题推理耗时](MAIN_METRICS.md) · 运行 `./n12 metrics` 从日志复算。

[Prompt 工程与小模型工具调用研究](PROMPT_RESEARCH.md) · Baseline 指官方后训练模型加短提示词，日志沿用 `base`。

[论文方法实测](PAPER_RESULTS.md) · [对照报告](RESULTS.md) · [1.7B 日志](results/n12-v6-5dt9VGV0/logs/) · [4B 日志](results/n12-v6-4b-8gFQKlVV/logs/) · [v6 清单](references/llm-tool-use-ft/data/v6/manifest.json)

</details>

## 复现与审计

在项目根目录运行。Jetson 是独立 Git 子模块，使用本次记录的提交。在 Jetson 目录执行 uv sync --frozen --group dev 准备本地 Python。Frigg 使用 projects/Lora_Training/.venv，环境锁在 references/llm-tool-use-ft/frigg/。需要物理 GPU 1、已缓存的 Qwen/Qwen3-1.7B；4B 命令从官方仓库下载固定版本。

|命令|用途|
|---|---|
|./n12 report|离线生成统一总表与 CSV|
|./n12 verify-report|校验结果，发现差异时退出并指出文件|
|./n12 refine|在 Frigg 上复测规则、最终 JSON、示例和精简提示|
|./n12 branch-study|在 GPU 0 保留原 JSON 规则，验证分支示例和短规则|
|./n12 grounding-study|复测去掉并行示例读数及冗余规则的候选|
|./n12 ablate|在 Frigg 上对两款模型各跑 14 组验证集提示消融|
|./n12 audit n12-v6-ablcJ4g5R3I|重放验证集消融、复算电量和场景组配对区间|
|./n12 papers|在 Frigg 为两款模型各跑十种论文方法的提示词适配，共 8,000 题次|
|./n12 audit n12-v6-paper7w0Gziax|回放论文方法实验，复算能耗、分组成绩和配对区间|
|./n12 staged|在 Frigg 依次测试 1.7B、4B 的工具选择和独立诊断，复用已缓存的官方权重|
|./n12 audit n12-v6-stageNPPpNaPI|重放两种尺寸的分阶段输出，并复算 GPU 电量|
|./n12 build|离线生成 v6，检查数据及评测代码|
|./n12 audit|本地重放 1.7B 的三组输出，核对得分和电量，不需要 GPU|
|./n12 audit n12-v6-4b-8gFQKlVV|重放 4B 的两组输出|
|./n12 base4b|创建新目录，只测试 Qwen3-4B Baseline 和 Prompt|
|./n12 zero|使用 Frigg 已有的 1.7B、1.7B 合并 LoRA 和 4B 权重，在新目录评测无 N12 提示词组，不训练|
|./n12 audit n12-v6-zerolPK5l4uI|本地核对无提示词组的输入、预测和能耗|
|./n12 run|创建新目录，1.7B 训练、三组测试、取回、核验|
|./n12 train|只训练 1.7B，输出运行 ID|
|./n12 eval ID|对已训练的 1.7B 做首次测试|
|./n12 collect ID|重新取回该次日志并核验|

每个实验独立保存在 Frigg 的 projects/Lora_Training/outputs/ID 和本地 results/ID。仅 1.7B 有 model/adapter 和 model/merged；本地取回 adapter，权重不入 Git。Jetson 仓库的本地备份在 results/n12-v6-5dt9VGV0/jetson.bundle，未推送时可以从该文件克隆子模块。

无提示词实验复用 n12-v6-5dt9VGV0/model/merged 和 n12-v6-4b-8gFQKlVV/backbone。small 和 large 独立记日志；input_*.txt 是首题模板渲染结果。仅移除项目系统消息，保留原生工具协议；无重试、无格式提醒。诊断和严格成功指标依赖指定 JSON，跨提示词比较时请先看调用计划。

## 设计

- [生成器](references/llm-tool-use-ft/build.py) 从已清理的教师轨迹和六工具规则回放取样，不请求教师 API。保留旧版 sft_qwen3 目录，新版独立存放在 data/v6。训练 1600、验证 200、测试 400，四类各占 25%。测试 244 种不同用户文本、52 个场景组，双/三工具各 50 题，条件继续/停止各 50 题，拒绝写操作/不支持各 50 题。包含 7 个训练未见并行组合的样本，涉及 3 种组合。分组、完整问题文本及快照跨集查重；同一模板的变体仍可能相似。题型均衡不等于七个诊断状态等量或真实流量。
- [训练](references/llm-tool-use-ft/train_scripts/train_lora.py)：Qwen3-1.7B BF16，r=16、alpha=32、dropout=0.05、学习率 2e-4、2 轮、8×2 有效批量 16、种子 42。仅监督助手回合，共 3000 个，无截断。以验证集每类计划准确率与严格成功率的平均值再取四类平均，选择第 376 步（0.825，第一轮 0.810）。测试不参与选优。
- [推理](references/llm-tool-use-ft/train_scripts/eval_sft.py)：同一 RTX PRO 6000，批量 16，关闭思考、贪心、每轮 256 token、最多 6 次工具调用、零重试。Baseline 和合并后的 LoRA 使用短提示，Prompt 使用 v2。系统、用户、六个工具定义和当前实际调用拿到的观测进入模型，标准答案仅评分可见。
- [评分](Jetson/n12_agent/plan.py)：计划核对工具名、参数、次数、必要顺序；独立工具顺序可换，也允许串行。Macro-F1 对七个状态分别算 F1 后等权平均。严格整题还要求合法 JSON、状态、动作、证据和摘要同时通过。摘要检查为启发式，不能代替人工语义复核。
