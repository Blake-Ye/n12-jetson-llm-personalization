# N12 · Energy-Efficient LLM Personalization on Embedded Edge Hardware

同一条设备诊断请求交给本地 Qwen3 模型，写更详细的系统提示词还是提前做 LoRA 微调，哪种方案能在 Jetson Orin Nano 上以更低能耗稳定完成任务？本项目在 RTX PRO 6000 工作站记录 LoRA 训练耗电，并在 8 GB NVIDIA Jetson Orin Nano（15 W 模式）上完成 **30 组完整部署矩阵**（3 尺寸 × 5 方法 × 4-bit/8-bit，共 12,000 次主测试）、14 组条件确认（2,800 次）、14 组工作站 Prompt 消融（5,600 次）、前缀缓存对照、短时重复性测量与 180 次真机故障注入实验。

**[阅读完整英文论文 (PDF)](report/paper/N12_paper.pdf)** · **[LaTeX 源码](report/paper/N12_paper.tex)** · **[Overleaf 源码包](report/paper/N12_paper-Overleaf.zip)** · **[4-bit 与 8-bit 全量对照](results/closure/8bit.md)** · **[4-bit 对照](results/closure/4bit.md)** · **[交互计算回本点](docs/n12-energy.html)**

## 核心实验范围与目录结构

| 目录 | 角色 | 内容说明 |
|---|---|---|
| [report/](report/README.md) | 论文交付 | 12 页双栏英文论文（[N12_paper.pdf](report/paper/N12_paper.pdf)、[N12_paper.tex](report/paper/N12_paper.tex)、Overleaf ZIP 及 [4 张矢量图脚本](report/paper/scripts/make_figures.py)） |
| [Jetson/](Jetson/) | Agent 核心子模块 | 6 个只读诊断工具、回放执行器与共享严格评分器 |
| [platforms/workstation/](platforms/workstation/README.md) | 工作站流程 | 1,600 / 200 / 400 数据构建、Prompt 消融、加权 LoRA 训练、权重合并与量化、GPU 训练能耗记录 |
| [platforms/jetson/](platforms/jetson/README.md) | 板端部署 | Jetson 15 W 推理回放、前缀 KV 缓存测试、硬件保护脚本与真机故障注入 |
| [analysis/](analysis/README.md) | 离线复算与核验 | 从逐题原始日志重放评分、积分 VDD_IN 功耗、计算 52 场景组配对 Bootstrap 95% 置信区间 |
| [results/](results/README.md) | 实验数据与总表 | 统一归档表（[overview.md](results/closure/overview.md)、[precision.csv](results/closure/precision.csv)）及全部逐题日志 |
| [docs/](docs/reproduction.md) | 复现与专题归档 | [复现手册](docs/reproduction.md)、[补测协议](docs/precision.md)、[交互回本计算器](docs/n12-energy.html) 与 [专题报告](docs/reports/) |

## 主要结论速览

- **个性化收益**：相对经 14 组消融筛选的共享 Prompt 基线，LoRA 在各尺寸和精度下将端到端严格成功率提升 **42.00–74.50 个百分点**。
- **量化与尺寸交互**：从 4-bit (`Q4_K_M`) 升至 8-bit (`Q8_0`) 时，0.6B Balanced LoRA 主测升至 **91.75%** 且相同轨迹解码提速 **11.3%**（50.43 vs. 45.33 tokens/s），但内存增长故障仍漏检 12/22；1.7B Balanced LoRA 条件成对通过率翻倍（36% → 72%）、内存增长召回达 **20/22**、真机故障注入 **30/30** 全通过；4B Balanced LoRA 在 4-bit 已饱和（96.50%，81/100 对），升至 8-bit 无精度收益且剩余可用内存压缩至 **710 MiB**。
- **缓存与能耗回本**：开启跨请求前缀 KV 缓存后，输出长度、轮次和超预算循环主导单题能耗；同尺寸 Balanced LoRA 需 **44,566–131,222 次**请求（按有效诊断仅 **2,374–9,370 次**）收回训练用电，跨尺寸以小模型 LoRA 替代 4B Prompt 仅需 **4,641–10,346 次**请求。
- **板端推荐档位**：超低能耗选 `0.6B Balanced LoRA 8-bit`（18.50 J/成功，需配外部内存泄漏看门狗）；默认综合推荐 `1.7B Balanced LoRA 8-bit`（93.75% 主测，42.54 J/成功，剩余 3.1–3.4 GiB 内存）；最高条件泛化选 `4B Balanced LoRA 4-bit`（96.50% 主测，85.5% 条件确认，76.04 J/成功）。

## 快速开始

在仓库根目录执行：

~~~bash
./n12 help
./n12 summary
~~~

本地核验代码、文档链接与全部归档实验数据（需先初始化子模块与 `Jetson/.venv`）：

~~~bash
git submodule update --init --recursive
(cd Jetson && uv sync --frozen --group dev)
./n12 test
./n12 verify-report
~~~

| 目的 | 命令 | 说明 |
|---|---|---|
| 复核现有实验数据 | `./n12 verify-report` | 只读复算本地逐题日志与总表，发现不一致即报错 |
| 重建实验总表与 CSV | `./n12 report` | 从本地日志刷新 [results/closure/](results/closure/README.md)，不启动推理 |
| 重绘论文图表并编译 PDF | `./n12 paper` | 核验数据后运行矢量图脚本、本地编译 [N12_paper.pdf](report/paper/N12_paper.pdf) 并打包 Overleaf ZIP |
| 本地单元测试与链接检查 | `./n12 test` | 运行工作站测试套件与仓库文档链接检查 |
| 重建主数据集 | `./n12 build` | 在工作站代码目录重建 1,600 / 200 / 400 主数据集并测试 |

模型权重不随仓库分发。完整训练与真机部署步骤见 [docs/reproduction.md](docs/reproduction.md)。
