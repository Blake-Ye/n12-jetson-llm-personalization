# N12 · 复现与审计

[项目首页](../README.md) · [统一实验总表](../results/closure/README.md) · [Orin 部署与验收](../platforms/jetson/README.md)

## 运行环境

以下命令均在仓库根目录运行。[Agent 与对话](../platforms/jetson/agent_and_chat/) 是独立 Git 子模块。首次使用时，在该子模块目录执行 `uv sync --frozen --group dev` 准备本地 Python。数据生成脚本复用其中的工具定义和回放接口，运行 `./n12 distill` 采集教师轨迹，用 `./n12 build` 从已归档的教师数据离线建集。这两个命令都不需要连接 Frigg 或 Jetson。

Frigg 训练使用 `projects/Lora_Training/.venv`，依赖版本见 [frigg/](../platforms/workstation/frigg/)。原版 1.7B 训练使用物理 GPU 1 和已缓存的 `Qwen/Qwen3-1.7B`。4B 命令从官方仓库下载固定版本。

## 选择实验

| 目的 | 入口 |
|---|---|
| 阅读或复核已有数据 | [部署概览](../results/closure/overview.md) · `./n12 verify-report` |
| 采集教师轨迹、生成数据集 | [数据生成说明](../platforms/data_generation/README.md) · [冻结数据](../platforms/data_generation/data/) |
| 查微调参数和量化步骤 | [工作站说明](../platforms/workstation/README.md) · [追加尺寸训练](../platforms/workstation/lora_training/train_by_variant/train_and_quantize_0_6b_4b.sh) |
| 在 Orin 上重新测量 | [部署](../platforms/jetson/README.md) · [0.6B 4-bit 对照](precision.md) · [8-bit 全量队列](../results/jetson-q8/README.md) |
| 核对历史复测、现场与缓存 | [多尺寸协议](../results/sizes-v1/design.md) · [原始记录](../results/README.md) |

重新测量时使用独立输出目录。现场实验需要在板端用 nvcc 将 [load_probe.cu](../platforms/jetson/experiments/load_probe.cu) 编译为 `outputs/closure/load_probe`。早期分批现场、缓存和复测的运行记录独立保留，当前 8-bit 队列只跑主测与条件确认。

原始测量中，1.7B E4 Q8 的复测、现场和缓存日志均已写完后，启动脚本报错退出。后续从 0.6B E3 接续。另有一次早期中断的 18 条现场记录，单独归档。温度文件按实际采集范围保存，早期任务没有单独的加载期记录。

## 命令

[数据生成](../platforms/data_generation/README.md) · [Frigg 工作站流程](../platforms/workstation/README.md) · [Jetson 部署](../platforms/jetson/README.md) · [报告编译](../report/README.md) · [0.6B 4-bit 补测协议](precision.md)

下方 run 和 train 是早期基线。正式报告的 Standard、Branch、Balanced LoRA 都使用 3 轮、学习率 0.00015，分别由工作站的加权训练脚本启动。

`./n12 verify-report` 只读检查统一总表。`report`、`metrics` 及部分 `audit` 命令会重新生成相应报告。训练、远程评测和取回日志需要配置 `frigg` SSH 别名。

### 数据生成与本地核验

|命令|用途|
|---|---|
|`./n12 map`|按任务定位文件，无需安装 Python|
|`./n12 summary`|查看板端结果和量化精度覆盖，无需模型|
|`./n12 test`|运行本地数据、评分、训练逻辑及文档测试|
|`./n12 paper`|核验并编译英文报告与 Overleaf 工程|
|`./n12 verify-report`|校验结果，发现差异时退出并指出文件|
|`./n12 report`|离线生成统一总表与 CSV|
|`./n12 metrics`|从 v6 日志重建 [30 组七项指标表](reports/MAIN_METRICS.md)|
|`./n12 distill --help`|查看采集教师轨迹和导出 SFT 样本的参数|
|`./n12 build`|从归档轨迹离线重建 `platforms/data_generation/data/v6/`，检查数据及评测代码|
|`./n12 audit`|本地重放 1.7B 的三组输出，核对得分和电量，不需要 GPU|
|`./n12 audit n12-v6-4b-8gFQKlVV`|重放 4B 的两组输出|
|`./n12 audit n12-v6-zerolPK5l4uI`|本地核对无提示词组的输入、预测和能耗|
|`./n12 audit n12-v6-stageNPPpNaPI`|重放两种尺寸的分阶段输出，并复算 GPU 电量|
|`./n12 audit n12-v6-paper7w0Gziax`|核对两种尺寸、两种调用协议的原始输出与能耗|
|`./n12 audit n12-v6-ablcJ4g5R3I`|重放验证集消融、复算电量和场景组配对区间|

### Frigg 训练、评测与日志取回

|命令|用途|
|---|---|
|`./n12 run`|创建新目录，1.7B 训练、三组测试、取回、核验|
|`./n12 train`|只训练 1.7B，输出运行 ID|
|`./n12 eval ID`|对已训练的 1.7B 做首次测试|
|`./n12 collect ID`|重新取回该次日志并核验|
|`./n12 base4b`|创建新目录，只测试 Qwen3-4B Baseline 和 Prompt|
|`./n12 ablate`|在 Frigg 上对两款模型各跑 14 组验证集提示消融|

早期提示词实验可通过上面的 `audit` 命令离线复核。设计见[论文方法](reports/PAPER_RESULTS.md)和[逐项消融](reports/ABLATION.md)。

## v6 基线与原始日志

[1.7B 日志](../results/n12-v6-5dt9VGV0/logs/) · [4B 日志](../results/n12-v6-4b-8gFQKlVV/logs/) · [v6 数据清单](../platforms/data_generation/data/v6/manifest.json)

每个实验独立保存在 Frigg 的 `projects/Lora_Training/outputs/ID` 和本地 `results/ID`。在这两组基线实验中，只有 1.7B 包含 `model/adapter` 和 `model/merged`。本地取回 adapter，权重不入 Git。Jetson 子模块的本地备份位于 `results/n12-v6-5dt9VGV0/jetson.bundle`，可用于克隆未推送的版本。

无提示词实验复用 `n12-v6-5dt9VGV0/model/merged` 和 `n12-v6-4b-8gFQKlVV/backbone`。`small` 和 `large` 独立记日志，`input_*.txt` 是首题模板渲染结果。仅移除项目系统消息，保留原生工具协议，无重试、无格式提醒。诊断和严格成功指标依赖指定 JSON，跨提示词比较时请先看调用计划。

## v6 基线设计

- [生成器](../platforms/data_generation/dataset_builders/build_main_dataset.py) 从已清理的教师轨迹和六工具规则回放取样，不请求教师 API。保留旧版 sft_qwen3 目录，新版独立存放在 `platforms/data_generation/data/v6/`。训练 1600、验证 200、测试 400，四类各占 25%。测试 244 种不同用户文本、52 个场景组，双/三工具各 50 题，条件继续/停止各 50 题，拒绝写操作/不支持各 50 题。包含 7 个训练未见并行组合的样本，涉及 3 种组合。分组、完整问题文本及快照跨集查重。同一模板的变体仍可能相似。题型均衡不等于七个诊断状态等量或真实流量。
- [训练](../platforms/workstation/lora_training/train_lora.py) 使用 Qwen3-1.7B BF16，r=16、alpha=32、dropout=0.05、学习率 2e-4、2 轮、8×2 有效批量 16、种子 42。仅监督助手回合，共 3000 个，无截断。以验证集每类计划准确率与严格成功率的平均值再取四类平均，选择第 376 步（0.825，第一轮 0.810）。测试不参与选优。
- [推理](../platforms/workstation/model_evaluation/eval_sft.py) 使用同一 RTX PRO 6000，批量 16，关闭思考、贪心、每轮 256 token、最多 6 次工具调用、零重试。Baseline 和合并后的 LoRA 使用短提示，Prompt 使用 v2。系统、用户、六个工具定义和当前实际调用拿到的观测进入模型，标准答案仅评分可见。
- [评分](../platforms/jetson/agent_and_chat/n12_agent/plan.py) 时核对计划中的工具名、参数、次数和必要顺序。独立工具顺序可换，也允许串行。Macro-F1 对七个状态分别算 F1 后等权平均。严格整题还要求合法 JSON、状态、动作、证据和摘要同时通过。摘要检查为启发式，不能代替人工语义复核。
