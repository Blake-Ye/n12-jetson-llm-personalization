# N12 · Jetson Orin Nano 上的 Qwen3 设备诊断

[English](README.md) · 简体中文

N12 用六个只读工具查询系统负载、功耗、温度、服务、进程和日志。模型选择工具，依据返回的读数给出诊断和证据编号。诊断中的建议动作不会自动执行。

[论文](report/paper/N12_paper.pdf) · [实验记录](results/README.md) · [复现步骤](docs/reproduction.md) · [能耗计算器](docs/n12-energy.html)

## Jetson 实测

8 GB Orin Nano 使用 15 W 模式。30 组配置各运行相同的 400 题，单工具、并行、条件和无工具各 100 题。工具读数来自固定快照，延迟和整板能耗在设备上实测。

| Qwen3 | 量化 | Base | Prompt | Balanced LoRA | LoRA 秒/题 | LoRA 焦耳/成功 |
|---|---|---:|---:|---:|---:|---:|
| 0.6B | Q4_K_M | 15/400 | 51/400 | 330/400 | 1.75 | 19.80 |
| 0.6B | Q8_0 | 13/400 | 69/400 | 367/400 | 1.60 | 18.50 |
| 1.7B | Q4_K_M | 20/400 | 156/400 | 356/400 | 2.95 | 36.07 |
| 1.7B | Q8_0 | 51/400 | 162/400 | 375/400 | 3.39 | 42.54 |
| 4B | Q4_K_M | 94/400 | 184/400 | 386/400 | 6.76 | 76.04 |
| 4B | Q8_0 | 116/400 | 181/400 | 383/400 | 7.40 | 92.71 |

表中列出严格通过题数，要求调用计划、JSON 格式、状态、动作、引用和摘要全部通过。每成功一题的平均能耗 = 全部请求的 `VDD_IN` 总能耗（含失败请求）÷ 严格通过题数。末两列只统计 Balanced LoRA。

Base 与 Prompt 共用权重。论文的 Prompt 采用 [neither.md](platforms/workstation/prompts/neither.md)，Base 和各版 LoRA 采用 [base.md](platforms/workstation/prompts/base.md)。训练与提示词筛选在 RTX PRO 6000 工作站 Frigg 上完成。

[30 组完整指标](results/closure/precision.csv) · [配对 95% 区间](results/closure/precision_delta.csv) · [14 组条件确认](results/closure/precision_condition.csv) · [180 次现场试验](results/closure/live.csv)

## 本地核验

```bash
git clone --recursive https://github.com/Blake-Ye/n12-jetson-llm-personalization.git
cd n12-jetson-llm-personalization
uv sync --project platforms/jetson/agent_and_chat --frozen --group dev
./n12 test
./n12 verify-report
```

`verify-report` 从归档日志复算并比对结果，无需模型权重。`./n12 report` 将结果写入文件。`./n12 paper` 先核验数据，再构建[论文](report/README.md)。

## Jetson 命令行

在[已部署的板端](platforms/jetson/README.md)，对话窗口连接本机 18080 端口的共享服务。GGUF 权重需另行安装。

```bash
cd ~/projects/N12
./chat status
./chat list
./chat
```

`/tools` 列出工具和缺少的配置。`/chain` 回看上次调用，`/last` 补充原始读数，`/again` 重新执行问题。`/models` 选择已安装的模型。切换权重会重启共享服务。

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

`./n12 map` 输出目录结构，`./n12 map n12_chat` 列出指定目录的文件及用途。两者都随终端语言切换中英文。[N12.code-workspace](N12.code-workspace) 在 VS Code 中按模块折叠相关文件。

[数据生成](platforms/data_generation/README.md) · [训练与评分](platforms/workstation/README.md) · [Jetson](platforms/jetson/README.md) · [统计分析](analysis/README.md) · [提示消融](docs/reports/ABLATION.md)
