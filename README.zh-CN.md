# N12: Jetson Orin Nano 本地诊断 Agent 与能耗评测

[English](README.md) | 简体中文 | [代码讲解](#代码讲解)

嵌入式系统课程项目 N12 的代码、原始实验日志和论文仓库。我们在 8 GB 的 NVIDIA Jetson Orin Nano（15 W 模式）上部署了基于 Qwen3（0.6B、1.7B、4B）的只读系统诊断 Agent，对比提示词工程和 LoRA 微调在 4-bit（`Q4_K_M`）与 8-bit（`Q8_0`）GGUF 权重下的准确率、延迟、可用内存和整板 `VDD_IN` 能耗。训练与提示词消融在 RTX PRO 6000 工作站（`Frigg`）上完成，推理与功耗均在 Jetson 真机实测。

论文：[N12_paper.pdf](report/paper/N12_paper.pdf) | 30 组板端总表：[overview.md](results/closure/overview.md) | 4-bit vs 8-bit：[8bit.md](results/closure/8bit.md) | 回本计算器：[n12-energy.html](docs/n12-energy.html)

## 主要结果

Jetson 板端实测包含 12,000 次主测试（30 组 x 400 题，4 类题型各 100 题）、2,800 次独立条件确认测试（14 组 LoRA 配置 x 200 题）和 180 次现场故障注入。下表给出 400 题主测试中 `Base`、消融选定的 `Prompt` 基线（从 14 组验证变体、5,600 次推理中筛出）与 `Balanced LoRA` 的对比：

| 模型 | 方案（精度） | 严格通过 /400 | 条件题 /100 | 平均耗时 | 每成功能耗 | 内存增长检出 /22 |
|---|---|---:|---:|---:|---:|---:|
| 0.6B | Base (4-bit) | 3.75% | 3% | 2.11 s | 528.35 J | 0/22 |
| 0.6B | Prompt (4-bit) | 12.75% | 6% | 2.36 s | 176.47 J | 0/22 |
| 0.6B | Balanced LoRA (4-bit) | 82.50% | 65% | 1.75 s | 19.80 J | 1/22 |
| 0.6B | Balanced LoRA (8-bit) | 91.75% | 83% | 1.60 s | 18.50 J | 10/22 |
| 1.7B | Base (4-bit) | 5.00% | 0% | 3.36 s | 732.63 J | 0/22 |
| 1.7B | Prompt (4-bit) | 39.00% | 5% | 3.25 s | 90.97 J | 10/22 |
| 1.7B | Balanced LoRA (4-bit) | 89.00% | 72% | 2.95 s | 36.07 J | 15/22 |
| 1.7B | Balanced LoRA (8-bit) | 93.75% | 89% | 3.39 s | 42.54 J | 20/22 |
| 4B | Base (4-bit) | 23.50% | 11% | 7.22 s | 334.44 J | 1/22 |
| 4B | Prompt (4-bit) | 46.00% | 4% | 7.59 s | 179.67 J | 13/22 |
| 4B | Balanced LoRA (4-bit) | 96.50% | 97% | 6.76 s | 76.04 J | 19/22 |
| 4B | Balanced LoRA (8-bit) | 95.75% | 95% | 7.40 s | 92.71 J | 15/22 |

全部 30 组数据（含 8-bit `Base`/`Prompt`、`Standard LoRA` 和 `Branch LoRA`）见 [overview.md](results/closure/overview.md) 和 [precision.csv](results/closure/precision.csv)，4-bit 与 8-bit 的配对 Bootstrap 置信区间见 [precision_delta.csv](results/closure/precision_delta.csv)。独立的 100 对条件分支确认集只测了 14 组 LoRA 模型（未测 `Base`/`Prompt`），完整结果见 [precision_condition.csv](results/closure/precision_condition.csv)：切到 8-bit 后，Balanced LoRA 的成对通过数在 0.6B 上从 47/100 升至 57/100，1.7B 从 36/100 升至 72/100，4B 从 81/100 升至 83/100。

核心结论：

1. **Prompt vs LoRA**：即便在验证集上跑过 14 组提示词消融（5,600 次推理），6 组 Prompt 基线的严格成功率仍只有 12.75%–46.00%，4-bit 下条件题只有 4%–6%。换成 LoRA 后，同尺寸模型的严格成功率提高 42.00–74.50 个百分点，小模型才具备替代 4B 的准确率前提。
2. **4-bit vs 8-bit**：量化精度对三个尺寸的影响各不相同。0.6B 上 8-bit 不仅准确率更高（82.50% 升至 91.75%），同轨迹解码还快了 11.3%；1.7B 上 8-bit 虽然解码慢 12.4%，但条件成对通过率翻倍（36/100 升至 72/100），在 10 秒超时限制下有效成功率反超 4B 4-bit（93.75% vs 77.25%）；4B 在 4-bit 已到顶（96.50%），升到 8-bit 解码慢 10.9%、Balanced LoRA 没涨点（95.75%），可用统一内存还会压到 710–778 MiB。
3. **KV 前缀缓存与能耗回本**：在 `llama.cpp` 开启跨请求 KV 前缀缓存后，长提示词大部分命中缓存，同尺寸下靠缩短提示词几乎省不出电费。同尺寸同精度下，Balanced LoRA 需要 44,566–131,222 次请求才能收回工作站 GPU 训练耗电；1.7B 或 4B 从 4-bit Prompt 换成 8-bit Balanced LoRA 后，单次实测均耗反而更高，按请求数无法回本。真正把回本周期压下来的是跨尺寸降级：用微调后的 0.6B 或 1.7B 8-bit 替代 4B Prompt，4,641–10,346 次请求即可回本。

## 快速使用

```bash
git clone --recursive https://github.com/Blake-Ye/n12-jetson-llm-personalization.git
cd n12-jetson-llm-personalization

# 查看目录和 30 组板端汇总（无需 Python）
./n12 map
./n12 summary

# 安装测试依赖并核验原始日志
(cd platforms/jetson/agent_and_chat && uv sync --frozen --group dev)
./n12 test
./n12 verify-report
```

`./n12 report` 可从原始日志重建 `results/closure/` 汇总表，`./n12 paper` 会重绘插图并编译 `report/paper/N12_paper.pdf`，全部命令见 `./n12 help`。模型权重不放在仓库里，训练、量化和板端部署步骤见 [docs/reproduction.md](docs/reproduction.md)。

## 代码讲解

**答辩时用 VS Code 打开 [N12.code-workspace](N12.code-workspace)**。主文件左侧的小箭头可展开辅助模块，例如展开 `train_lora.py` 可看到损失和能耗代码。测试、依赖锁、共享链接与历史实验目录默认隐藏。用“文件 → 打开文件夹”直接打开项目根目录，就能查看完整文件树。

用 `./n12 map` 看项目结构。加目录名即可逐个查看文件的用途，例如 `./n12 map teacher_distillation`、`./n12 map lora_training`、`./n12 map n12_agent`、`./n12 map n12_chat`。同名目录可用完整相对路径区分，例如 `./n12 map platforms/jetson/tests`。标为“共享链接”的文件只读原实现一次即可。

| 讲解顺序 | 逐文件说明 | 要讲清的判断 |
|---|---|---|
| 1. 准备样本 | [蒸馏与数据集](platforms/data_generation/README.md#文件速查) | 教师轨迹要先校验。构造条件题时，保持问题相同，让第一项读数决定是否继续。 |
| 2. 训练与评估 | [训练及评分函数](platforms/workstation/README.md#训练与评分逐块讲解) · [文件清单](platforms/workstation/README.md#文件速查) | 哪些 token 参与损失、怎样选检查点、为什么选对工具仍可能失分。 |
| 3. 诊断与对话 | [Agent 与窗口](platforms/jetson/agent_and_chat/README.md#file-guide) | 模型提出调用，Python 读取证据并校验引用，终端负责展示。切换模型由用户命令触发。 |
| 4. 板端实测 | [服务、运行与现场实验](platforms/jetson/README.md#文件速查) | 回放题固定工具结果，现场实验真读传感器。两者的延迟和整板功率都在 Jetson 上测。 |
| 5. 从日志到论文 | [统计脚本](analysis/README.md#文件速查) · [论文绘图](report/README.md#文件速查) | 按题对齐结果，按场景组配对抽样，从每题的功率和时间算出总焦耳。 |

**用一道条件题串起来。** 输入 `Check GPU load. If it is at least 80%, also read the board temperatures.`，期望先调用 `get_gpu_and_power()`。若读到 79.9%，应停止；若读到 80%，才应再调用 `get_jetson_status()`。两次工具一起发出，说明模型还没看到第一项结果就决定了第二步。这里描述的是期望行为。

1. [会话入口](platforms/jetson/agent_and_chat/n12_chat/chat_session.py#L89) 区分本地命令和诊断问题。`/tools` 直接查目录；诊断问题进入 [run_diagnostic](platforms/jetson/agent_and_chat/n12_agent/agent.py#L415)。
2. [工具执行](platforms/jetson/agent_and_chat/n12_agent/agent.py#L84) 先分配证据编号，再请求[真实设备](platforms/jetson/agent_and_chat/n12_agent/telemetry.py#L360)或回放数据。`Tools: 0` 表示没有执行工具；只有看到失败记录才能认定探针报错。
3. [调用链](platforms/jetson/agent_and_chat/n12_chat/tool_chain.py) 按模型轮次显示请求和结果。`/chain` 重放上次调用，`/last` 还显示原始读数，`/again` 重新执行。运行时校验引用是否合法，离线评分还要核对标准计划和诊断内容。
4. [测量窗口](platforms/jetson/runtime/replay.py#L48) 以相邻两次功率的平均值乘实际时间间隔，逐段相加得到焦耳。每成功能耗 = 所有请求的总焦耳 ÷ 严格通过数，失败请求也消耗能量。

## 实验流程

| 阶段 | 任务 | 数据和模型去向 |
|---|---|---|
| [数据生成](platforms/data_generation/README.md) | 采集和校验教师轨迹，生成 v6、Branch、Balanced 数据集 | 数据保存在 `platforms/data_generation/data/` |
| [Frigg 工作站](platforms/workstation/README.md) | LoRA 训练、提示词消融、模型评估和 GGUF 量化 | 读取冻结数据集，导出供 Jetson 使用的模型 |
| [Jetson Orin Nano](platforms/jetson/README.md) | 运行诊断 Agent 和英文对话窗口，实测延迟、内存与整板能耗 | v6 数据只同步验证集、测试集和清单 |

在仓库根目录运行 `./n12 distill --help` 查看采集参数。`./n12 build` 从已归档的教师轨迹离线重建 v6 主数据集，无需连接 Frigg 或 Jetson。只复核论文结果时，直接运行 `./n12 verify-report`。

## Jetson 对话窗口

在[已部署的 Orin](platforms/jetson/README.md) 上执行以下命令。入口会核对本机 18080 端口的服务及实际加载的 GGUF 文件。

```bash
cd ~/projects/N12
./chat status
./chat models
./chat
```

输入 `你有几个工具？` 或 `/tools` 查看 6 个工具和缺少的参数。输入 `Check GPU load and power.` 查看实时读数。用 `/last` 查看证据，`/again` 重新采集，`/quit` 退出。英文窗口默认按轮次展示工具调用、参数、读数和证据编号。`/chain` 回看调用，`/trace off` 收起。输入 `/models` 或在 Shell 里运行 `./chat models`，用 ↑↓ 选择、PgUp/PgDn 翻页或输入完整编号，Enter 确认，Esc 取消。`./chat list` 列出 [27 个预设](platforms/jetson/README.md#对话和模型切换)和未配置的 GGUF。比如 `/m 11` 切到 1.7B Branch Q8。也可在窗口内输入 `/m 1`、`/m 2`、`/m 3`，分别切到 Balanced LoRA 的 0.6B Q8、1.7B Q8、4B Q4；在 Shell 里也可以用 `./chat use 2`。权重需要事先安装。切换会重启本项目的空闲模型服务，影响所有连接到它的客户端。

## 目录结构

```text
n12                                  本地命令入口（./n12 help）
platforms/data_generation/
  teacher_distillation/              教师轨迹采集、工具调用校验、SFT 样本导出
  dataset_builders/                  离线生成 v6、Branch、Balanced 数据集
  data/                              教师原始数据、冻结数据集和校验清单
platforms/workstation/
  prompts/                           训练与提示消融所用文本
  lora_training/                     LoRA 训练、损失权重和 GPU 能耗采集
    train_by_variant/                Standard、Branch、Balanced 和多尺寸训练脚本
  model_evaluation/                  回放评分、提示词消融与验证
  gguf_export/                       将已有 BF16 权重量化为 Q8 GGUF
  frigg/                             工作站环境与依赖锁
platforms/jetson/
  agent_and_chat/
    n12_agent/                       诊断 Agent、工具、遥测、数据结构与评分
    n12_chat/                        对话、终端窗口、工具目录与调用链
  chat                               板端 ./chat 启动入口
  service/                           模型切换、安装与启动 llama-server
  runtime/                           回放、功耗采样和硬件检查
  experiments/                       量化、缓存、条件确认和现场故障注入
analysis/                            离线汇总与自动核验（experiment_index.py、precision_study.py）
  frigg/                             工作站日志审计脚本
results/closure/                     最终汇总表（overview.md、precision.csv、precision_delta.csv）
report/paper/                        LaTeX 源码、矢量图、N12_paper.pdf 与 Overleaf 包
docs/                                reproduction.md、precision.md 与专题报告 reports/
```

## 相关文档

- Prompt 消融设计与验证日志：[docs/reports/ABLATION.md](docs/reports/ABLATION.md)、[validation.md](results/n12-v6-ablcJ4g5R3I/validation.md)
- 教师蒸馏与数据集生成：[platforms/data_generation/README.md](platforms/data_generation/README.md)
- Frigg 工作站训练流程与训练耗电：[platforms/workstation/README.md](platforms/workstation/README.md)、[training.csv](results/closure/training.csv)
- Jetson 板端说明与精度对照协议：[platforms/jetson/README.md](platforms/jetson/README.md)、[docs/precision.md](docs/precision.md)
- 离线复算、现场测试与缓存日志：[analysis/README.md](analysis/README.md)、[results/README.md](results/README.md)、[live.csv](results/closure/live.csv)、[cache.csv](results/closure/cache.csv)、[4bit.md](results/closure/4bit.md)
- 论文源码与编译说明：[report/README.md](report/README.md)、[N12_paper.tex](report/paper/N12_paper.tex)、[N12_paper-Overleaf.zip](report/paper/N12_paper-Overleaf.zip)
