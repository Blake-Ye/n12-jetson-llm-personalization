# Frigg 工作站 · LoRA 训练、评估与模型导出

[项目首页](../../README.md) · [板端接收模型](../jetson/README.md) · [训练能耗表](../../results/closure/training.csv)

数据集由[独立的数据生成脚本](../data_generation/README.md)构建。启动早期基线时，`run_frigg_jobs.sh` 将 [v6 数据集](../data_generation/data/v6/)、训练脚本和提示词复制到 Frigg 的新实验目录。Branch 和 Balanced 的训练脚本需要另行准备对应的数据集。

[逐文件速查](#文件速查) · [训练与评分逐块讲解](#训练与评分逐块讲解)

[train_scripts/](train_scripts/) 是供 Frigg、Orin 和历史哈希核验共用的符号链接目录。标有“共享链接”的文件指向同一份实现，只需读一次。训练脚本、消融和导出脚本由任务入口直接复制到远端的同一个 train_scripts/ 目录，保留真实文件名。Python 模块部署时用 `rsync -L` 将链接展开为独立文件。训练与评估目录中的跨目录依赖也使用链接，避免维护多份评分代码。

## 训练方案与对照

| 训练或对照 | 读哪里 | 作用 |
|---|---|---|
| Base / Prompt | [短指令](prompts/base.md) · [增强指令](prompts/neither.md) | 同一指令模型，改变给模型的规则和示例 |
| Standard LoRA | [训练入口](lora_training/train_lora.py) · [字段权重](lora_training/decision_loss.py) | 加权学习工具名、参数、诊断和动作 |
| Branch LoRA | [成对数据](../data_generation/dataset_builders/build_branch_dataset.py) · [分支训练](lora_training/train_by_variant/train_branch_ablation.sh) | 同一问题分别学习停止与继续 |
| Balanced LoRA | [均衡训练数据](../data_generation/dataset_builders/build_balanced_dataset.py) · [1.7B 训练与量化](lora_training/train_by_variant/train_balanced_1_7b.sh) | 保留分支加权，均衡句式并规范摘要 |
| 统一评估 | [eval_sft.py](model_evaluation/eval_sft.py) · [共享评分器](../jetson/agent_and_chat/n12_agent/plan.py) | 逐轮执行、校验调用计划与严格成功 |

## Frigg 环境与训练

远程训练在 Linux x86-64 NVIDIA 工作站上执行。先将 [frigg](frigg/) 中的 pyproject.toml 和 uv.lock 放到工作站的 ~/projects/Lora_Training 目录，安装 uv，确认 CUDA 驱动及模型权重可用。下列命令在工作站执行。

~~~bash
cd ~/projects/Lora_Training
uv sync --frozen
mkdir -p outputs
nvidia-smi
~~~

报告中的多尺寸脚本复用了已准备好的 Frigg 工作区。复现时使用新的输出目录，避免覆写历史实验。模型需提前缓存，使用前检查 GPU 编号和脚本中的相对路径。

1. [train_standard_lora.sh](lora_training/train_by_variant/train_standard_lora.sh) 展示加权训练及评估参数。0.6B 给同一脚本加 `--small`，选择 8 × 2，其他尺寸默认 2 × 8，有效批量均为 16。运行目录需要 backbone、v6、prompts 和 train_scripts。跨机复制 train_scripts 时需要解引用整个目录中的符号链接。
2. [train_balanced_1_7b.sh](lora_training/train_by_variant/train_balanced_1_7b.sh) 和 [train_and_quantize_0_6b_4b.sh](lora_training/train_by_variant/train_and_quantize_0_6b_4b.sh) 分别导出主力模型与其他尺寸。后者的参数及依赖见[多尺寸复现步骤](../../docs/reproduction.md#多尺寸追加实验)。这些脚本使用历史工作区的相对路径，空目录下无法直接运行。
3. 保留合并权重、量化后的 GGUF、校验值和训练日志。交给 Jetson 的是量化模型、提示词、评分代码及验证和测试数据。核对训练能耗用 train_energy_summary.json 和 train_power_samples.jsonl。

## 早期基线命令

以下命令从本地仓库根目录发起，需要配置 ssh frigg。它们会使用工作站 GPU，训练和评估后取回日志。

~~~bash
./n12 run
~~~

也可按 train、eval ID、collect ID 分步运行。[run_frigg_jobs.sh](run_frigg_jobs.sh) 保留早期 1.7B 基线和提示消融流程。该基线使用早期训练参数，不能代替报告中三种加权训练的对照。查阅现有实验仅需在根目录执行 ./n12 summary 和 ./n12 verify-report。

## 训练与评分逐块讲解

下面的源文件参与历史实验校验。按链接读原函数，可以把实验记录中的文件哈希直接与源码对上。

| 功能块 | 从哪读 | 输入、判断和输出 |
|---|---|---|
| 工具与标签 | [六条依赖关系](../data_generation/dataset_builders/data_prep.py#L50) · [判定规则](../data_generation/dataset_builders/data_prep.py#L193) · [模拟快照](../data_generation/dataset_builders/data_prep.py#L353) | 快照决定工具能读到什么；规则从实际观测推导状态与动作。依赖边表示允许追查的方向。 |
| 训练输入 | [工具检查](lora_training/train_lora.py#L45) · [参数](lora_training/train_lora.py#L159) · [展开对话](lora_training/train_lora.py#L206) | 校验六个工具的定义。每个助手回合生成一个训练样本，之前的消息作为上下文。 |
| 监督范围 | [标签掩码](lora_training/train_lora.py#L291) · [权重对齐](lora_training/train_lora.py#L315) | 前文和结束符之后的标签设为 `-100`，只学习当前助手回答及其结束符。用字符位置把字段权重映射回 token。 |
| 加权损失 | [权重](lora_training/decision_loss.py#L8) · [补齐](lora_training/decision_loss.py#L25) · [交叉熵](lora_training/decision_loss.py#L36) | 默认 1，工具标签 1.5，关键字段 2。启用分支加权时，关键决策位置可到 3；重叠取最大值。用前一位置预测下一 token，按有效目标数或训练器传入的批次计数归一化。 |
| 训练与选模 | [入口](lora_training/train_lora.py#L346) · [验证](lora_training/train_lora.py#L419) · [LoRA 配置](lora_training/train_lora.py#L491) · [优化设置](lora_training/train_lora.py#L505) · [保存](lora_training/train_lora.py#L555) | 训练低秩适配器。每类题的计划正确率和严格成功率各占一半，再对题型等权平均，按验证集得分选检查点，保存适配器与合并模型。 |
| 工作站能耗 | [训练阶段](lora_training/train_lora.py#L81) · [GPU 采样](lora_training/energy_monitor.py#L93) · [阶段汇总](lora_training/energy_monitor.py#L253) · [净能耗](lora_training/energy_monitor.py#L14) | 按时间累积 GPU 能耗。净能耗再减去空闲功率乘时长，最低为零。Jetson 整板功率由另一套传感器测量。 |
| 提示消融 | [移除规则](model_evaluation/ablation.py#L6) · [细化提示](model_evaluation/ablation.py#L54) · [分支](model_evaluation/ablation.py#L77) · [证据](model_evaluation/ablation.py#L88) | 固定验证题，只改提示内容。例如 `neither` 去掉并行和条件两条路由规则，仍保留示例。 |
| 其他提示格式 | [系统提示](model_evaluation/paper_prompts.py#L24) · [工具描述](model_evaluation/paper_prompts.py#L43) · [渲染](model_evaluation/paper_prompts.py#L57) · [解析](model_evaluation/paper_prompts.py#L104) | 将同一工具任务按对照方法编码，再把回复还原为可比较的调用。 |
| 逐轮执行 | [模拟工具](model_evaluation/eval_sft.py#L187) · [调用解析](model_evaluation/eval_sft.py#L649) · [诊断解析](model_evaluation/eval_sft.py#L698) · [单题循环](model_evaluation/eval_sft.py#L1014) · [批量调度](model_evaluation/eval_sft.py#L1202) | 根据当前回复执行工具、回填结果，再让模型决定继续或停止。工作站可批量调度，板端复用相同的单题逻辑。 |
| 计划匹配 | [实际调用](../jetson/agent_and_chat/n12_agent/plan.py#L13) · [预期调用](../jetson/agent_and_chat/n12_agent/plan.py#L28) · [比较](../jetson/agent_and_chat/n12_agent/plan.py#L45) | 补全默认参数，比较工具、参数与重复次数。同一轮内顺序不限；有依赖或明确要求并行时，还要核对轮次。 |
| 严格成功 | [证据](../jetson/agent_and_chat/n12_agent/plan.py#L70) · [摘要](../jetson/agent_and_chat/n12_agent/plan.py#L81) · [逐题评分](model_evaluation/eval_sft.py#L793) · [汇总](model_evaluation/eval_sft.py#L897) | 计划、严格 JSON、状态、动作、证据和摘要必须全部通过。引用要覆盖本次执行成功的观测，不能照抄教师编号。 |

## 文件速查

### `platforms/workstation/`

| 文件 | 用途 |
|---|---|
| [run_frigg_jobs.sh](run_frigg_jobs.sh) | 为早期基线创建远端目录，同步输入，调度训练、评估与日志回收。 |

### `platforms/workstation/lora_training/`

| 文件 | 用途 |
|---|---|
| [train_lora.py](lora_training/train_lora.py) | 渲染每个助手回合，训练 LoRA，按验证结果选模型，保存适配器及合并权重。 |
| [decision_loss.py](lora_training/decision_loss.py) | 给工具、参数和分支决策分配 token 权重，计算加权交叉熵。 |
| [energy_monitor.py](lora_training/energy_monitor.py) | 采样工作站 GPU 功率，分阶段积分并计算扣除空闲功率后的能耗。 |
| [ablation.py](lora_training/ablation.py) | 共享链接 → model_evaluation：生成删减规则、示例和证据要求的提示词对照组。 |
| [data_prep.py](lora_training/data_prep.py) | 共享链接 → dataset_builders：定义工具依赖、模拟快照、诊断阈值与标准答案。 |
| [eval_sft.py](lora_training/eval_sft.py) | 共享链接 → model_evaluation：逐轮解析模型输出、执行模拟工具并计算计划与严格成功率。 |
| [paper_prompts.py](lora_training/paper_prompts.py) | 共享链接 → model_evaluation：将不同论文方法的工具格式渲染成输入，再解析各自的输出。 |
| [plan.py](lora_training/plan.py) | 共享链接 → n12_agent：校验工具名、参数、依赖顺序、证据和摘要。 |

### `platforms/workstation/lora_training/train_by_variant/`

| 文件 | 用途 |
|---|---|
| [train_standard_lora.sh](lora_training/train_by_variant/train_standard_lora.sh) | 训练 Standard LoRA 并与两种提示基线比较；0.6B 使用 --small。 |
| [train_branch_ablation.sh](lora_training/train_by_variant/train_branch_ablation.sh) | 分别测试成对数据、分支加权及二者组合。 |
| [train_balanced_1_7b.sh](lora_training/train_by_variant/train_balanced_1_7b.sh) | 训练 1.7B Balanced LoRA，从同一合并权重导出 Q4 和 Q8。 |
| [train_and_quantize_0_6b_4b.sh](lora_training/train_by_variant/train_and_quantize_0_6b_4b.sh) | 按实验名选择 0.6B 或 4B 骨干、训练集和目标量化精度。 |

### `platforms/workstation/model_evaluation/`

| 文件 | 用途 |
|---|---|
| [eval_sft.py](model_evaluation/eval_sft.py) | 逐轮解析模型输出、执行模拟工具并计算计划与严格成功率。 |
| [ablation.py](model_evaluation/ablation.py) | 生成删减规则、示例和证据要求的提示词对照组。 |
| [paper_prompts.py](model_evaluation/paper_prompts.py) | 将不同论文方法的工具格式渲染成输入，再解析各自的输出。 |
| [run_prompt_ablation.sh](model_evaluation/run_prompt_ablation.sh) | 在相同验证集上比较 1.7B 和 4B 的提示变体。 |
| [data_prep.py](model_evaluation/data_prep.py) | 共享链接 → dataset_builders：定义工具依赖、模拟快照、诊断阈值与标准答案。 |
| [energy_monitor.py](model_evaluation/energy_monitor.py) | 共享链接 → lora_training：采样工作站 GPU 功率，分阶段积分并计算扣除空闲功率后的能耗。 |
| [plan.py](model_evaluation/plan.py) | 共享链接 → n12_agent：校验工具名、参数、依赖顺序、证据和摘要。 |

### `platforms/workstation/gguf_export/`

| 文件 | 用途 |
|---|---|
| [export_q8.sh](gguf_export/export_q8.sh) | 将已有 BF16 对照模型转换成 Q8_0，并记录源文件及产物校验值。 |

### `platforms/workstation/frigg/`

| 文件 | 用途 |
|---|---|
| [pyproject.toml](frigg/pyproject.toml) | 声明训练环境、Python 版本和依赖。 |
| [uv.lock](frigg/uv.lock) | 固定工作站依赖版本，供 uv sync --frozen 使用。 |

### `platforms/workstation/prompts/`

| 文件 | 用途 |
|---|---|
| [base.md](prompts/base.md) | Base 与 LoRA 共用的短系统提示。 |
| [prompt.md](prompts/prompt.md) | 带诊断规则和示例的完整增强提示。 |
| [neither.md](prompts/neither.md) | 去掉两条路由规则的变体，论文选用的 Prompt 对照。 |
| [compact.md](prompts/compact.md) | 压缩版提示，用于比较指令长度。 |
| [grounded.md](prompts/grounded.md) | 强调读数来自工具结果的提示。 |
| [router.md](prompts/router.md) | 分阶段实验第一步：选择工具和参数。 |
| [diagnosis.md](prompts/diagnosis.md) | 分阶段实验第二步：根据返回的证据下结论。 |

### `platforms/workstation/tests/`

| 文件 | 用途 |
|---|---|
| [test_training_and_replay_edges.py](tests/test_training_and_replay_edges.py) | 检查 JSON 解析、并行评分、训练掩码和能耗采样边界。 |
| [test_experiment_index.py](tests/test_experiment_index.py) | 核对结果表、文档链接、部署清单和离线统计。 |
| [test_train_scripts.py](tests/test_train_scripts.py) | 检查训练输入、损失权重、用电记录和回放评分。 |

### `platforms/workstation/train_scripts/`

| 文件 | 用途 |
|---|---|
| [ablation.py](train_scripts/ablation.py) | 共享链接 → model_evaluation：生成删减规则、示例和证据要求的提示词对照组。 |
| [data_prep.py](train_scripts/data_prep.py) | 共享链接 → dataset_builders：定义工具依赖、模拟快照、诊断阈值与标准答案。 |
| [decision_loss.py](train_scripts/decision_loss.py) | 共享链接 → lora_training：给工具、参数和分支决策分配 token 权重，计算加权交叉熵。 |
| [energy_monitor.py](train_scripts/energy_monitor.py) | 共享链接 → lora_training：采样工作站 GPU 功率，分阶段积分并计算扣除空闲功率后的能耗。 |
| [eval_sft.py](train_scripts/eval_sft.py) | 共享链接 → model_evaluation：逐轮解析模型输出、执行模拟工具并计算计划与严格成功率。 |
| [paper_prompts.py](train_scripts/paper_prompts.py) | 共享链接 → model_evaluation：将不同论文方法的工具格式渲染成输入，再解析各自的输出。 |
| [plan.py](train_scripts/plan.py) | 共享链接 → n12_agent：校验工具名、参数、依赖顺序、证据和摘要。 |
| [train_lora.py](train_scripts/train_lora.py) | 共享链接 → lora_training：渲染每个助手回合，训练 LoRA，按验证结果选模型，保存适配器及合并权重。 |
