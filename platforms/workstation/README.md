# 工作站 · 数据、微调与模型导出

[项目首页](../../README.md) · [板端接收模型](../jetson/README.md) · [训练能耗表](../../results/closure/training.csv)

## 文件怎么找

- **数据** · [build.py](build.py) 生成主集，[conditional_data.py](conditional_data.py) 生成成对条件数据，[e4_data.py](e4_data.py) 生成均衡数据和确认题。[data/](data/) 只存数据与清单。
- **提示词** · [prompts/](prompts/) 存放原文，[ablation.py](train_scripts/ablation.py) 删改规则和示例，[run_ablation.sh](train_scripts/run_ablation.sh) 在工作站执行验证。
- **训练与导出** · [train_scripts/](train_scripts/) 包含训练、评估与量化代码。[frigg.sh](frigg.sh) 是本地远程任务入口，[frigg/](frigg/) 锁定工作站依赖。
- **历史复核** · [analysis/frigg/](../../analysis/frigg/) 集中存放分析脚本。当前目录的同名符号链接保留旧命令，修改时只需编辑原文件。

## 本地检查数据

在仓库根目录执行。已归档的数据可以直接读取。只有修改生成规则后才需要重建。

~~~bash
./n12 test
./n12 build
~~~

[build.py](build.py) 从本地教师轨迹与规则样本构建 [主数据集](data/v6/manifest.json)。训练、验证、测试分别有 1,600、200、400 条，四种题型等量。生成器检查场景、问题和完整快照跨集合重复。测试题的 gold_diagnosis 仅供评分，不能放入模型输入。

| 训练或对照 | 读哪里 | 作用 |
|---|---|---|
| Base / Prompt | [短指令](prompts/base.md) · [增强指令](prompts/neither.md) | 同一指令模型，改变给模型的规则和示例 |
| Standard LoRA | [训练入口](train_scripts/train_lora.py) · [字段权重](train_scripts/decision_loss.py) | 加权学习工具名、参数、诊断和动作 |
| Branch LoRA | [成对数据](conditional_data.py) · [分支训练](train_scripts/run_conditional.sh) | 同一问题分别学习停止与继续 |
| Balanced LoRA | [均衡训练数据](e4_data.py) · [1.7B 训练与量化](train_scripts/run_e4.sh) | 保留分支加权，均衡句式并规范摘要 |
| 统一评估 | [eval_sft.py](train_scripts/eval_sft.py) · [共享评分器](../../Jetson/n12_agent/plan.py) | 逐轮执行、校验调用计划与严格成功 |

## Frigg 环境与训练

远程训练在 Linux x86-64 NVIDIA 工作站上执行。先将 [frigg](frigg/) 中的 pyproject.toml 和 uv.lock 放到工作站的 ~/projects/Lora_Training 目录，安装 uv，确认 CUDA 驱动及模型权重可用。下列命令在工作站执行。

~~~bash
cd ~/projects/Lora_Training
uv sync --frozen
mkdir -p outputs
nvidia-smi
~~~

报告中的多尺寸脚本复用了已准备好的 Frigg 工作区。复现时使用新的输出目录，避免覆写历史实验。模型需提前缓存，使用前检查 GPU 编号和脚本中的相对路径。

1. [run_weighted.sh](train_scripts/run_weighted.sh) 展示加权训练及评估参数。0.6B 通过 [run_06b.sh](train_scripts/run_06b.sh) 选择 8 × 2，其他尺寸默认 2 × 8，有效批量均为 16。运行目录需要 backbone、v6、prompts 和 train_scripts。跨机复制 train_scripts 时要解引用 plan.py 和 data_prep.py 两个符号链接。
2. [run_e4.sh](train_scripts/run_e4.sh) 和 [finish_sizes.sh](train_scripts/finish_sizes.sh) 分别导出主力模型与其他尺寸。后者的参数及依赖见[多尺寸复现步骤](../../docs/reproduction.md#多尺寸追加实验)。这些脚本使用历史工作区的相对路径，空目录下无法直接运行。
3. 保留合并权重、量化后的 GGUF、校验值和训练日志。交给 Jetson 的是量化模型、提示词、评分代码及验证和测试数据。核对训练能耗用 train_energy_summary.json 和 train_power_samples.jsonl。

## 早期基线命令

以下命令从本地仓库根目录发起，需要配置 ssh frigg。它们会使用工作站 GPU，训练和评估后取回日志。

~~~bash
./n12 run
~~~

也可按 train、eval ID、collect ID 分步运行。[frigg.sh](frigg.sh) 保留早期 1.7B 基线和提示消融流程。该基线使用早期训练参数，不能代替报告中三种加权训练的对照。查阅现有实验仅需在根目录执行 ./n12 summary 和 ./n12 verify-report。
