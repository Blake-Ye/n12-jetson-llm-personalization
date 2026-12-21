# N12 · Jetson 设备诊断与能耗评估

我们比较三种尺寸的 Qwen3，研究提示词和 LoRA 微调如何影响诊断准确率、延迟和能耗。Frigg 负责训练，Jetson Orin Nano 负责推理，本地从日志复算结果。

**[看论文](report/paper/N12_paper.pdf) · [看 30 组结果](results/closure/overview.md) · [对比 4-bit 与 8-bit](results/closure/8bit.md) · [算能源回本点](docs/n12-energy.html)**

## 先找到要改的文件

```text
n12                                  本地命令入口，运行 ./n12 help
Jetson/n12_agent/                    Agent 核心子模块，telemetry.py 读设备，plan.py 校验调用计划
platforms/workstation/               工作站 · 准备数据、提示词、模型
  build.py                           生成训练集、验证集和测试集
  prompts/                           base.md 是短指令，neither.md 是消融后选定的提示词
  train_scripts/                     ablation.py 构造消融，train_lora.py 训练，eval_sft.py 闭环评测
platforms/jetson/                    板端 · deploy.sh 从本机同步到 Orin
  service/                           安装依赖、启动模型服务
  runtime/                           replay.py 测逐题推理，guard.py 检查硬件
  experiments/                       量化对照、缓存、条件确认与现场故障
analysis/                            离线复算 · experiment_index.py 生成并核验总表
  frigg/                             核对工作站日志，分析 Prompt 和 LoRA 消融
results/closure/                     看 overview.md，取数用 precision.csv
report/paper/                        论文源文件、矢量图和交付 PDF
docs/                                reproduction.md 记录运行步骤，reports/ 保留专题实验
```

在终端运行 `./n12 map` 可查看同一份目录说明。用 VS Code 打开 [N12.code-workspace](N12.code-workspace) 可以折叠配套脚本、隐藏原始日志和兼容链接。直接打开仓库文件夹可查看所有文件。

<details>
<summary>English code guide · 从数据生成到板端评测</summary>

Follow one diagnostic request through the project. Some archived runs record source checksums, so the notes for those files live here.

| Stage | Where to look | What to look for |
|---|---|---|
| Dataset | [build.py](platforms/workstation/build.py) · [data_prep.py](platforms/workstation/utils/data_prep.py) | `make_row` replays tool calls. `derive_ground_truth` turns the returned readings into a diagnosis and lists the supporting evidence IDs. |
| Prompt selection | [ablation.py](platforms/workstation/train_scripts/ablation.py) · [paper_prompts.py](platforms/workstation/train_scripts/paper_prompts.py) | `prompts()` builds 14 validation variants. The selected `neither` variant removes both routing rules. Separate experiments vary tool descriptions and call formats. |
| LoRA training | [train_lora.py](platforms/workstation/train_scripts/train_lora.py) · [decision_loss.py](platforms/workstation/train_scripts/decision_loss.py) | Each assistant turn becomes a training example. The loss ignores the input and gives extra weight to decisions such as stopping or calling another tool. |
| Training energy | [energy_monitor.py](platforms/workstation/train_scripts/energy_monitor.py) | `GpuEnergyMonitor` integrates GPU power over time on Frigg and records each training phase separately. |
| Jetson inference | [serve.sh](platforms/jetson/service/serve.sh) · [replay.py](platforms/jetson/runtime/replay.py) | The local server generates one turn at a time. `measured()` records elapsed time and integrates whole-board power over the request. |
| Scoring | [eval_sft.py](platforms/workstation/train_scripts/eval_sft.py) · [plan.py](Jetson/n12_agent/plan.py) | `_case_steps` returns observations after each batch. `_score_rollout` checks the full plan, final JSON, diagnosis, evidence and summary. |
| Results | [experiment_index.py](analysis/experiment_index.py) · [precision_study.py](analysis/precision_study.py) | `./n12 verify-report` rebuilds the comparisons in memory and checks them against the saved tables. |

</details>

| 想做什么 | 从这里开始 |
|---|---|
| 找 Prompt 是怎么选的 | [14 组消融设计](docs/reports/ABLATION.md) · [验证结果](results/n12-v6-ablcJ4g5R3I/validation.md) |
| 改数据或微调 | [工作站流程](platforms/workstation/README.md) · [训练能耗](results/closure/training.csv) |
| 在板端推理或测功耗 | [Jetson 使用说明](platforms/jetson/README.md) · [4-bit 补测协议](docs/precision.md) |
| 查评分、置信区间或原始数据 | [复算代码](analysis/README.md) · [实验索引](results/README.md) · [4-bit 对照](results/closure/4bit.md) |
| 修改或提交论文 | [论文说明](report/README.md) · [LaTeX](report/paper/N12_paper.tex) · [Overleaf 包](report/paper/N12_paper-Overleaf.zip) |

## 快速使用

浏览数据无需安装依赖。运行 `./n12 map` 找文件，`./n12 summary` 看结果，`./n12 help` 看全部命令。

首次本地核验时，在仓库根目录执行以下命令。

```bash
git submodule update --init --recursive
(cd Jetson && uv sync --frozen --group dev)
./n12 test
./n12 verify-report
```

`./n12 report` 从本地日志更新总表，`./n12 paper` 重绘图表并编译 PDF。远程训练、部署和模型准备见[复现手册](docs/reproduction.md)。仓库不含模型权重。

## 如何读结果

主表包括 3 个尺寸、5 种方案和 2 种精度，共 30 组，每组使用同一批 400 题。条件确认另有 [14 组 × 200 题](results/closure/precision_condition.csv)。主测使用真实板端推理和冻结的工具返回，[现场故障](results/closure/live.csv)与[缓存](results/closure/cache.csv)来自独立实验。

| Balanced LoRA 配置 | 严格成功 | J/成功 | 需要注意 |
|---|---:|---:|---|
| 0.6B 8-bit | 91.75% | 18.50 | 内存增长只检出 10/22 |
| 1.7B 8-bit | 93.75% | 42.54 | 内存增长检出 20/22，条件确认通过 72/100 对 |
| 4B 4-bit | 96.50% | 76.04 | 主测成功率最高，平均每题 6.76 秒 |

原始指标见 [precision.csv](results/closure/precision.csv)，比较量化前后差异时同时看[配对区间](results/closure/precision_delta.csv)。
