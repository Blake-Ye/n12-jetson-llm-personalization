# Frigg · LoRA training and evaluation / LoRA 训练与评估

[Datasets / 数据集](../data_generation/README.md) · [Jetson](../jetson/README.md) · [GPU energy / GPU 能耗](../../results/closure/training.csv)

## Workstation / 工作站环境

Frigg runs training, validation and GGUF conversion on an RTX PRO 6000. The [environment files](frigg/) belong in `~/projects/Lora_Training` on the workstation. Model weights must already be available for offline runs.

Frigg 使用 RTX PRO 6000 完成训练、验证和 GGUF 转换。[环境文件](frigg/)位于工作站的 `~/projects/Lora_Training`。离线训练需要预先准备模型权重。

```bash
cd ~/projects/Lora_Training
uv sync --frozen
mkdir -p outputs
nvidia-smi
```

From the project root, `./n12 run` starts the original 1.7B baseline via SSH. `./n12 train`, `./n12 eval ID` and `./n12 collect ID` run the individual stages. The runner copies v6 and prompts, follows the [Python symlinks](train_scripts/) and places launch scripts beside the modules in the remote `train_scripts/` directory.

在项目根目录运行 `./n12 run`，通过 SSH 启动早期 1.7B 基线。也可分别运行 `./n12 train`、`./n12 eval ID` 和 `./n12 collect ID`，完成训练、评估和日志回收。任务脚本同步 v6 和提示词，展开 [Python 符号链接](train_scripts/)，将启动脚本与模块放入远端同一个 `train_scripts/` 目录。

## Experiments / 实验配置

| Method / 方法 | English | 中文 |
|---|---|---|
| Base, Prompt | Same weights, different instructions: [base](prompts/base.md) and [neither](prompts/neither.md). | 共享权重。前者使用短提示，后者从完整提示中删除两条路由规则。 |
| Standard LoRA | Weight tool names, arguments, status and action. `--small` uses 8 × 2 instead of 2 × 8. | 对工具名、参数、状态和动作加权。`--small` 将批量和梯度累积从 2 × 8 改为 8 × 2，有效批量仍为 16。 |
| Branch LoRA | Combine paired stop/continue examples with extra weight on branch decisions. | 同一问题配停止与继续两条轨迹，对分支决策额外加权。 |
| Balanced LoRA | Balance conditional wording and standardize teacher summaries. | 均衡条件题句式，统一教师摘要格式。 |

Variant scripts require their own datasets, backbones and conversion tools. The [multi-size runs](../../results/sizes-v1/design.md) use relative paths from the archived Frigg workspace.

各训练脚本需要相应数据、骨干模型和转换工具。[多尺寸实验](../../results/sizes-v1/design.md)使用归档工作区的相对路径。

## Training and scoring / 训练与评分

| Source / 源码 | English | 中文 |
|---|---|---|
| [data_prep:50](../data_generation/dataset_builders/data_prep.py#L50) · [data_prep:193](../data_generation/dataset_builders/data_prep.py#L193) · [data_prep:353](../data_generation/dataset_builders/data_prep.py#L353) | Reference rules use the observations returned by each probe. | 依赖关系限定可追查的方向，判定规则根据实测或模拟观测生成参考答案。 |
| [train_lora:45](lora_training/train_lora.py#L45) · [train_lora:159](lora_training/train_lora.py#L159) · [train_lora:206](lora_training/train_lora.py#L206) | Each assistant turn becomes one example with the preceding messages as context. | 每个助手回合对应一个训练样本，前文作为上下文。 |
| [train_lora:291](lora_training/train_lora.py#L291) · [train_lora:315](lora_training/train_lora.py#L315) | Mask the prefix and tokens after EOS with `-100`. Align field weights with token offsets. | 前文及结束符之后的标签设为 `-100`，根据 token 偏移对齐字段权重。 |
| [decision_loss:8](lora_training/decision_loss.py#L8) · [decision_loss:25](lora_training/decision_loss.py#L25) · [decision_loss:36](lora_training/decision_loss.py#L36) | Token weights: 1 by default, 1.5 for tool tags, 2 for decision fields and up to 3 for branch decisions. Overlaps take the maximum. | 普通 token 权重为 1，工具标签 1.5，关键字段 2，分支决策最高 3。重叠取最大值。 |
| [train_lora:346](lora_training/train_lora.py#L346) · [train_lora:419](lora_training/train_lora.py#L419) · [train_lora:491](lora_training/train_lora.py#L491) · [train_lora:505](lora_training/train_lora.py#L505) · [train_lora:555](lora_training/train_lora.py#L555) | Average plan accuracy and strict success within each task type, then average across types for checkpoint selection. | 先在每类题内平均计划准确率与严格成功率，再对题型等权平均。按验证分数选检查点，保存适配器和合并模型。 |
| [train_lora:81](lora_training/train_lora.py#L81) · [energy_monitor:93](lora_training/energy_monitor.py#L93) · [energy_monitor:253](lora_training/energy_monitor.py#L253) · [energy_monitor:14](lora_training/energy_monitor.py#L14) | Integrate GPU power by phase. Net energy subtracts idle power times duration, with a floor of zero. | 按阶段积分 GPU 功率，净能耗扣除空闲功率乘时长，最低为零。 |
| [ablation:6](model_evaluation/ablation.py#L6) · [ablation:54](model_evaluation/ablation.py#L54) · [ablation:77](model_evaluation/ablation.py#L77) · [ablation:88](model_evaluation/ablation.py#L88) | Vary prompt rules and examples on the validation split. | 固定验证集，比较路由规则、示例和证据要求。 |
| [paper_prompts:24](model_evaluation/paper_prompts.py#L24) · [paper_prompts:43](model_evaluation/paper_prompts.py#L43) · [paper_prompts:57](model_evaluation/paper_prompts.py#L57) · [paper_prompts:104](model_evaluation/paper_prompts.py#L104) | Render and parse alternative function-calling formats. | 按各对照方法渲染提示并解析工具调用。 |
| [eval_sft:187](model_evaluation/eval_sft.py#L187) · [eval_sft:649](model_evaluation/eval_sft.py#L649) · [eval_sft:698](model_evaluation/eval_sft.py#L698) · [eval_sft:1014](model_evaluation/eval_sft.py#L1014) · [eval_sft:1202](model_evaluation/eval_sft.py#L1202) | Parse each turn, execute requested tools and return observations to the model until a final response or budget limit. | 逐轮解析、执行工具并回填观测，直到得到最终回答或达到预算。 |
| [plan:13](https://github.com/Blake-Ye/n12-jetson-agent/blob/8bb3749d6ec978e3c83a83dc9a71a69c9df3091f/n12_agent/plan.py#L13) · [plan:28](https://github.com/Blake-Ye/n12-jetson-agent/blob/8bb3749d6ec978e3c83a83dc9a71a69c9df3091f/n12_agent/plan.py#L28) · [plan:45](https://github.com/Blake-Ye/n12-jetson-agent/blob/8bb3749d6ec978e3c83a83dc9a71a69c9df3091f/n12_agent/plan.py#L45) | Match normalized arguments and call counts. Check stages for dependencies or explicit parallel requests. | 补齐默认参数后比较调用次数与参数；有依赖或明确要求并行时检查轮次。 |
| [plan:70](https://github.com/Blake-Ye/n12-jetson-agent/blob/8bb3749d6ec978e3c83a83dc9a71a69c9df3091f/n12_agent/plan.py#L70) · [plan:81](https://github.com/Blake-Ye/n12-jetson-agent/blob/8bb3749d6ec978e3c83a83dc9a71a69c9df3091f/n12_agent/plan.py#L81) · [eval_sft:793](model_evaluation/eval_sft.py#L793) · [eval_sft:897](model_evaluation/eval_sft.py#L897) | Strict success requires the plan, raw JSON, status, action, evidence and summary to pass. | 计划、严格 JSON、状态、动作、证据和摘要必须全部通过。 |

## Files / 文件索引

### `platforms/workstation/`

| File / 文件 | English | 中文 |
|---|---|---|
| [run_frigg_jobs.sh](run_frigg_jobs.sh) | Stage baseline inputs, run Frigg jobs and collect logs. | 为早期基线创建远端目录，同步输入，调度训练、评估与日志回收。 |

### `platforms/workstation/lora_training/`

| File / 文件 | English | 中文 |
|---|---|---|
| [train_lora.py](lora_training/train_lora.py) | Render assistant turns, train and select a checkpoint, then save the adapter and merged model. | 渲染每个助手回合，训练 LoRA，按验证结果选模型，保存适配器及合并权重。 |
| [decision_loss.py](lora_training/decision_loss.py) | Weight decision tokens and compute cross-entropy. | 给工具、参数和分支决策分配 token 权重，计算加权交叉熵。 |
| [energy_monitor.py](lora_training/energy_monitor.py) | Sample GPU power by phase and calculate gross and idle-adjusted energy. | 采样工作站 GPU 功率，分阶段积分并计算扣除空闲功率后的能耗。 |
| [ablation.py](lora_training/ablation.py) | Link to model_evaluation: Vary routing rules, examples and grounding instructions. | 共享链接 → model_evaluation：生成删减规则、示例和证据要求的提示词对照组。 |
| [data_prep.py](lora_training/data_prep.py) | Link to dataset_builders: Define tool dependencies, snapshots and rules for reference diagnoses. | 共享链接 → dataset_builders：定义工具依赖、模拟快照、诊断阈值与标准答案。 |
| [eval_sft.py](lora_training/eval_sft.py) | Link to model_evaluation: Replay tool calls turn by turn and score the plan and final diagnosis. | 共享链接 → model_evaluation：逐轮解析模型输出、执行模拟工具并计算计划与严格成功率。 |
| [paper_prompts.py](lora_training/paper_prompts.py) | Link to model_evaluation: Render and parse alternative function-calling formats. | 共享链接 → model_evaluation：将不同论文方法的工具格式渲染成输入，再解析各自的输出。 |
| [plan.py](lora_training/plan.py) | Link to n12_agent: Check calls, arguments, dependencies, evidence and summaries. | 共享链接 → n12_agent：校验工具名、参数、依赖顺序、证据和摘要。 |

### `platforms/workstation/lora_training/train_by_variant/`

| File / 文件 | English | 中文 |
|---|---|---|
| [train_standard_lora.sh](lora_training/train_by_variant/train_standard_lora.sh) | Compare Standard LoRA with both prompt baselines. Use --small for 0.6B. | 训练 Standard LoRA 并与两种提示基线比较；0.6B 使用 --small。 |
| [train_branch_ablation.sh](lora_training/train_by_variant/train_branch_ablation.sh) | Isolate paired data, branch weighting and their combination. | 分别测试成对数据、分支加权及二者组合。 |
| [train_balanced_1_7b.sh](lora_training/train_by_variant/train_balanced_1_7b.sh) | Train 1.7B Balanced LoRA and export Q4 and Q8 from the same merged model. | 训练 1.7B Balanced LoRA，从同一合并权重导出 Q4 和 Q8。 |
| [train_and_quantize_0_6b_4b.sh](lora_training/train_by_variant/train_and_quantize_0_6b_4b.sh) | Select the 0.6B or 4B backbone, dataset and quantization by run name. | 按实验名选择 0.6B 或 4B 骨干、训练集和目标量化精度。 |

### `platforms/workstation/model_evaluation/`

| File / 文件 | English | 中文 |
|---|---|---|
| [eval_sft.py](model_evaluation/eval_sft.py) | Replay tool calls turn by turn and score the plan and final diagnosis. | 逐轮解析模型输出、执行模拟工具并计算计划与严格成功率。 |
| [ablation.py](model_evaluation/ablation.py) | Vary routing rules, examples and grounding instructions. | 生成删减规则、示例和证据要求的提示词对照组。 |
| [paper_prompts.py](model_evaluation/paper_prompts.py) | Render and parse alternative function-calling formats. | 将不同论文方法的工具格式渲染成输入，再解析各自的输出。 |
| [run_prompt_ablation.sh](model_evaluation/run_prompt_ablation.sh) | Compare prompt variants on the same validation split at 1.7B and 4B. | 在相同验证集上比较 1.7B 和 4B 的提示变体。 |
| [data_prep.py](model_evaluation/data_prep.py) | Link to dataset_builders: Define tool dependencies, snapshots and rules for reference diagnoses. | 共享链接 → dataset_builders：定义工具依赖、模拟快照、诊断阈值与标准答案。 |
| [energy_monitor.py](model_evaluation/energy_monitor.py) | Link to lora_training: Sample GPU power by phase and calculate gross and idle-adjusted energy. | 共享链接 → lora_training：采样工作站 GPU 功率，分阶段积分并计算扣除空闲功率后的能耗。 |
| [plan.py](model_evaluation/plan.py) | Link to n12_agent: Check calls, arguments, dependencies, evidence and summaries. | 共享链接 → n12_agent：校验工具名、参数、依赖顺序、证据和摘要。 |

### `platforms/workstation/gguf_export/`

| File / 文件 | English | 中文 |
|---|---|---|
| [export_q8.sh](gguf_export/export_q8.sh) | Quantize BF16 controls to Q8_0 and hash inputs and outputs. | 将已有 BF16 对照模型转换成 Q8_0，并记录源文件及产物校验值。 |

### `platforms/workstation/frigg/`

| File / 文件 | English | 中文 |
|---|---|---|
| [pyproject.toml](frigg/pyproject.toml) | Training dependencies and supported Python versions. | 声明训练环境、Python 版本和依赖。 |
| [uv.lock](frigg/uv.lock) | Exact workstation package versions. | 固定工作站依赖版本，供 uv sync --frozen 使用。 |

### `platforms/workstation/prompts/`

| File / 文件 | English | 中文 |
|---|---|---|
| [base.md](prompts/base.md) | Short prompt shared by Base and LoRA. | Base 与 LoRA 共用的短系统提示。 |
| [prompt.md](prompts/prompt.md) | Full prompt with diagnostic rules and examples. | 带诊断规则和示例的完整增强提示。 |
| [neither.md](prompts/neither.md) | Paper Prompt baseline with both routing rules removed. | 去掉两条路由规则的变体，论文选用的 Prompt 对照。 |
| [compact.md](prompts/compact.md) | Shortened instructions for prompt-length comparisons. | 压缩版提示，用于比较指令长度。 |
| [grounded.md](prompts/grounded.md) | Instructions that tie claims to observed values. | 强调读数来自工具结果的提示。 |
| [router.md](prompts/router.md) | First stage: choose tools and arguments. | 分阶段实验第一步：选择工具和参数。 |
| [diagnosis.md](prompts/diagnosis.md) | Second stage: interpret the returned evidence. | 分阶段实验第二步：根据返回的证据下结论。 |

### `platforms/workstation/tests/`

| File / 文件 | English | 中文 |
|---|---|---|
| [test_training_and_replay_edges.py](tests/test_training_and_replay_edges.py) | Test parser boundaries, parallel scoring, masking and power sampling. | 检查 JSON 解析、并行评分、训练掩码和能耗采样边界。 |
| [test_experiment_index.py](tests/test_experiment_index.py) | Check report tables, links, deployment files and statistics. | 核对结果表、文档链接、部署清单和离线统计。 |
| [test_train_scripts.py](tests/test_train_scripts.py) | Test training inputs, loss weights, energy logs and replay scoring. | 检查训练输入、损失权重、用电记录和回放评分。 |

### `platforms/workstation/train_scripts/`

| File / 文件 | English | 中文 |
|---|---|---|
| [ablation.py](train_scripts/ablation.py) | Link to model_evaluation: Vary routing rules, examples and grounding instructions. | 共享链接 → model_evaluation：生成删减规则、示例和证据要求的提示词对照组。 |
| [data_prep.py](train_scripts/data_prep.py) | Link to dataset_builders: Define tool dependencies, snapshots and rules for reference diagnoses. | 共享链接 → dataset_builders：定义工具依赖、模拟快照、诊断阈值与标准答案。 |
| [decision_loss.py](train_scripts/decision_loss.py) | Link to lora_training: Weight decision tokens and compute cross-entropy. | 共享链接 → lora_training：给工具、参数和分支决策分配 token 权重，计算加权交叉熵。 |
| [energy_monitor.py](train_scripts/energy_monitor.py) | Link to lora_training: Sample GPU power by phase and calculate gross and idle-adjusted energy. | 共享链接 → lora_training：采样工作站 GPU 功率，分阶段积分并计算扣除空闲功率后的能耗。 |
| [eval_sft.py](train_scripts/eval_sft.py) | Link to model_evaluation: Replay tool calls turn by turn and score the plan and final diagnosis. | 共享链接 → model_evaluation：逐轮解析模型输出、执行模拟工具并计算计划与严格成功率。 |
| [paper_prompts.py](train_scripts/paper_prompts.py) | Link to model_evaluation: Render and parse alternative function-calling formats. | 共享链接 → model_evaluation：将不同论文方法的工具格式渲染成输入，再解析各自的输出。 |
| [plan.py](train_scripts/plan.py) | Link to n12_agent: Check calls, arguments, dependencies, evidence and summaries. | 共享链接 → n12_agent：校验工具名、参数、依赖顺序、证据和摘要。 |
| [train_lora.py](train_scripts/train_lora.py) | Link to lora_training: Render assistant turns, train and select a checkpoint, then save the adapter and merged model. | 共享链接 → lora_training：渲染每个助手回合，训练 LoRA，按验证结果选模型，保存适配器及合并权重。 |
