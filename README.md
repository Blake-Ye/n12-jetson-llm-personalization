# N12 · Jetson 设备诊断与能耗评估

同一条故障请求交给 Qwen3，写更详细的提示词和提前做 LoRA 微调，哪种方案能用更少的电完成正确诊断？我们在 Frigg 记录训练用电，再在 Jetson Orin Nano 上比较 0.6B、1.7B、4B 的准确率、延迟和模组能耗。

**[阅读英文报告](report/N12.pdf)** · **[查看 4-bit 对照](results/closure/4bit.md)** · **[4-bit 与 8-bit 全量对照](results/closure/8bit.md)** · **[交互计算回本点](docs/n12-energy.html)** · [Overleaf 工程](report/N12-Overleaf.zip)

## 一条任务怎么走

例如，用户要求先查系统负载，只有负载高才列出最占 CPU 的七个进程。模型先发出调用，执行器返回读数，再由模型决定是否继续。若进程探针失败，模型应报告证据不足。只统计答案长度或工具名称，都会漏掉这道题的关键决策。

| 阶段 | 入口 | 输入和输出 |
|---|---|---|
| 1 · 工作站 | [platforms/workstation](platforms/workstation/README.md) | 生成数据，验证提示词，训练 LoRA，合并并量化权重。保留 GPU 训练能耗 |
| 2 · 板端 | [platforms/jetson](platforms/jetson/README.md) | 部署模型，测量回放、缓存与现场故障。保留每轮调用、延迟和功率采样 |
| 3 · 复算 | [analysis](analysis/README.md) | 按相同题目配对，从原始日志复核成功率、耗时、焦耳数和置信区间 |
| 4 · 交付 | [report](report/README.md) | 按章节编辑英文稿，编译 PDF 并生成 Overleaf ZIP |

[Jetson/](Jetson/) 是独立的 Agent 核心子模块，提供六个只读工具及共享评分规则。两个平台都依赖它。主测试在真机上回放固定快照，现场实验读取实际硬件。两种成绩分开报告。

## 快速开始

在仓库根目录执行。前两条命令无需 Python、GPU 或 SSH。

~~~bash
./n12 help
./n12 summary
~~~

首次准备本地环境需要 Git 子模块访问权限和 uv。已有环境可直接从测试开始。

~~~bash
git submodule update --init --recursive
(cd Jetson && uv sync --frozen --group dev)
./n12 test
./n12 verify-report
~~~

| 目的 | 命令 | 影响 |
|---|---|---|
| 复核现有数据 | ./n12 verify-report | 只读复算已归档的本地结果，发现差异时退出 |
| 更新实验总表 | ./n12 report | 重建 [结果视图和 CSV](results/README.md)，不启动推理 |
| 更新 PDF 和源码包 | ./n12 paper | 先核验数据，再调用本地 TeX 引擎。详见[编译说明](report/README.md) |
| 重建 1,600 / 200 / 400 条主数据 | ./n12 build | 在工作站代码目录重建数据并运行测试 |

需要重新训练或部署时，先读对应的平台说明。[完整命令与历史实验](docs/reproduction.md) 区分早期基线、报告使用的加权微调和多尺寸追加实验。模型权重和设备环境不随仓库分发。

## 怎么读结果

[全部板端配置](results/closure/overview.md) · [0.6B 补测协议](docs/precision.md) · [专题报告归档](docs/reports/)

- [主测试](results/closure/metrics.csv)每组 400 道，四种题型各 100 道。先看严格通过率，再比较秒/题、J/题与 J/成功。最后一项把失败请求的耗电也算入分子。
- [条件确认](results/closure/generalization.csv)按数据集名称筛选。最新确认集有 100 对请求，每对包含应停和应继续两种情况。
- [现场故障](results/closure/live.csv)先确认故障是否成立，再区分诊断命中与摘要也通过。工作站测量 GPU 功率，板端测量模组输入功率。
- [原始日志目录](results/README.md)按实验批次归档。查一条结论的来源，先看总表对应行的 predictions 或 source 字段。

旧路径 references/llm-tool-use-ft/ 已迁至 platforms/workstation/。旧 orin/ 的部署脚本在 platforms/jetson/，离线汇总脚本在 analysis/。板端运行目录仍叫 orin/，现有日志路径保持不变。
