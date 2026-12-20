# N12 · 复现与审计

[项目首页](../README.md) · [统一实验总表](../results/closure/README.md) · [Orin 部署与验收](../platforms/jetson/README.md)

## 运行环境

以下命令均在仓库根目录运行。[Jetson](../Jetson/) 是独立 Git 子模块，使用主仓库记录的提交。首次使用时，在该子模块目录执行 `uv sync --frozen --group dev` 准备本地 Python。

Frigg 训练使用 `projects/Lora_Training/.venv`，依赖版本见 [frigg/](../platforms/workstation/frigg/)。原版 1.7B 训练使用物理 GPU 1 和已缓存的 `Qwen/Qwen3-1.7B`。4B 命令从官方仓库下载固定版本。

## 多尺寸追加实验

先看[实验设计](../results/sizes-v1/design.md)和[数据导航](../results/README.md)。复核已归档的结果只需要在本地运行 `./n12 verify-report`。以下步骤用于在已有环境中重新测量，需独立的空输出目录。

1. Frigg 在已有 `outputs/conditional-F95MKzQx` 环境执行 [finish_sizes.sh](../platforms/workstation/train_scripts/finish_sizes.sh)，依次传入 `06-e4 4b-e3 4b-e4`。脚本复用 E3、E4 数据、Qwen3 权重与 llama.cpp 编译产物，导出 GGUF 和哈希。训练记录含 GPU 功率样本。
2. 在[已部署的 Orin](../platforms/jetson/README.md) 上准备 15 W 模式、原有模型和空闲默认服务。新 GGUF 放在 `models/sizes-v1/`，哈希文件采用[这里的命名](../results/sizes-v1/checksums/)，按实际导出的模型生成。把 [freeze.json](../results/sizes-v1/freeze.json)、[existing.sha256](../results/sizes-v1/checksums/existing.sha256) 和 [blind.jsonl](../results/e4/blind.jsonl) 放到 `outputs/sizes-v1/`。用板端 nvcc 将 [load_probe.cu](../platforms/jetson/load_probe.cu) 编译为 `outputs/closure/load_probe`。
3. 在板端项目根目录执行 `bash orin/size_queue.sh`。复现脚本把原先分批启动的任务串行化，遇到已有测量文件会退出。4B 实验临时停用空闲的项目默认服务，退出后恢复。运行时不要更新脚本或并行推理。

原始测量中，1.7B E4 Q8 的复测、现场和缓存日志均已写完后，启动脚本报错退出。后续从 0.6B E3 接续。另有一次早期中断的 18 条现场记录，单独归档。温度文件按实际采集范围保存，早期任务没有单独的加载期记录。

## 命令

[工作站流程](../platforms/workstation/README.md) · [Jetson 部署](../platforms/jetson/README.md) · [报告编译](../report/README.md) · [0.6B 4-bit 补测协议](precision.md)

下方 run 和 train 是早期基线。正式报告的 Standard、Branch、Balanced LoRA 都使用 3 轮、学习率 0.00015，分别由工作站的加权训练脚本启动。

`./n12 verify-report` 只读检查统一总表。`report`、`metrics` 及部分 `audit` 命令会重新生成相应报告。训练、远程评测和取回日志需要配置 `frigg` SSH 别名。

### 本地生成与核验

|命令|用途|
|---|---|
|`./n12 summary`|查看板端结果和量化精度覆盖，无需模型|
|`./n12 test`|运行本地数据、评分、训练逻辑及文档测试|
|`./n12 paper`|核验并编译英文报告与 Overleaf 工程|
|`./n12 verify-report`|校验结果，发现差异时退出并指出文件|
|`./n12 report`|离线生成统一总表与 CSV|
|`./n12 metrics`|从 v6 日志重建 [30 组七项指标表](reports/MAIN_METRICS.md)|
|`./n12 build`|离线生成 v6，检查数据及评测代码|
|`./n12 audit`|本地重放 1.7B 的三组输出，核对得分和电量，不需要 GPU|
|`./n12 audit n12-v6-4b-8gFQKlVV`|重放 4B 的两组输出|
|`./n12 audit n12-v6-zerolPK5l4uI`|本地核对无提示词组的输入、预测和能耗|
|`./n12 audit n12-v6-stageNPPpNaPI`|重放两种尺寸的分阶段输出，并复算 GPU 电量|
|`./n12 audit n12-v6-paper7w0Gziax`|回放论文方法实验，复算能耗、分组成绩和配对区间|
|`./n12 audit n12-v6-ablcJ4g5R3I`|重放验证集消融、复算电量和场景组配对区间|

### Frigg 训练、评测与日志取回

|命令|用途|
|---|---|
|`./n12 run`|创建新目录，1.7B 训练、三组测试、取回、核验|
|`./n12 train`|只训练 1.7B，输出运行 ID|
|`./n12 eval ID`|对已训练的 1.7B 做首次测试|
|`./n12 collect ID`|重新取回该次日志并核验|
|`./n12 base4b`|创建新目录，只测试 Qwen3-4B Baseline 和 Prompt|

### Frigg 提示词对照

|命令|用途|
|---|---|
|`./n12 zero`|使用 Frigg 已有的 1.7B、1.7B 合并 LoRA 和 4B 权重，在新目录评测无 N12 提示词组，不训练|
|`./n12 staged`|在 Frigg 依次测试 1.7B、4B 的工具选择和独立诊断，复用已缓存的官方权重|
|`./n12 papers`|在 Frigg 为两款模型各跑十种论文方法的提示词适配，共 8,000 题次|
|`./n12 ablate`|在 Frigg 上对两款模型各跑 14 组验证集提示消融|
|`./n12 refine`|在 Frigg 上复测规则、最终 JSON、示例和精简提示|
|`./n12 branch-study`|在 GPU 0 保留原 JSON 规则，验证分支示例和短规则|
|`./n12 grounding-study`|复测去掉并行示例读数及冗余规则的候选|

## v6 基线与原始日志

[1.7B 日志](../results/n12-v6-5dt9VGV0/logs/) · [4B 日志](../results/n12-v6-4b-8gFQKlVV/logs/) · [v6 数据清单](../platforms/workstation/data/v6/manifest.json)

每个实验独立保存在 Frigg 的 `projects/Lora_Training/outputs/ID` 和本地 `results/ID`。在这两组基线实验中，只有 1.7B 包含 `model/adapter` 和 `model/merged`。本地取回 adapter，权重不入 Git。Jetson 子模块的本地备份位于 `results/n12-v6-5dt9VGV0/jetson.bundle`，可用于克隆未推送的版本。

无提示词实验复用 `n12-v6-5dt9VGV0/model/merged` 和 `n12-v6-4b-8gFQKlVV/backbone`。`small` 和 `large` 独立记日志，`input_*.txt` 是首题模板渲染结果。仅移除项目系统消息，保留原生工具协议，无重试、无格式提醒。诊断和严格成功指标依赖指定 JSON，跨提示词比较时请先看调用计划。

## v6 基线设计

- [生成器](../platforms/workstation/build.py) 从已清理的教师轨迹和六工具规则回放取样，不请求教师 API。保留旧版 sft_qwen3 目录，新版独立存放在 data/v6。训练 1600、验证 200、测试 400，四类各占 25%。测试 244 种不同用户文本、52 个场景组，双/三工具各 50 题，条件继续/停止各 50 题，拒绝写操作/不支持各 50 题。包含 7 个训练未见并行组合的样本，涉及 3 种组合。分组、完整问题文本及快照跨集查重。同一模板的变体仍可能相似。题型均衡不等于七个诊断状态等量或真实流量。
- [训练](../platforms/workstation/train_scripts/train_lora.py) 使用 Qwen3-1.7B BF16，r=16、alpha=32、dropout=0.05、学习率 2e-4、2 轮、8×2 有效批量 16、种子 42。仅监督助手回合，共 3000 个，无截断。以验证集每类计划准确率与严格成功率的平均值再取四类平均，选择第 376 步（0.825，第一轮 0.810）。测试不参与选优。
- [推理](../platforms/workstation/train_scripts/eval_sft.py) 使用同一 RTX PRO 6000，批量 16，关闭思考、贪心、每轮 256 token、最多 6 次工具调用、零重试。Baseline 和合并后的 LoRA 使用短提示，Prompt 使用 v2。系统、用户、六个工具定义和当前实际调用拿到的观测进入模型，标准答案仅评分可见。
- [评分](../Jetson/n12_agent/plan.py) 时核对计划中的工具名、参数、次数和必要顺序。独立工具顺序可换，也允许串行。Macro-F1 对七个状态分别算 F1 后等权平均。严格整题还要求合法 JSON、状态、动作、证据和摘要同时通过。摘要检查为启发式，不能代替人工语义复核。
