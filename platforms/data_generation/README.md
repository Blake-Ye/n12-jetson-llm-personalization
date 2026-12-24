# Teacher distillation and datasets / 教师蒸馏与数据集

[Project](../../README.md) · [项目首页](../../README.zh-CN.md) · [Frigg](../workstation/README.md) · [Jetson](../jetson/README.md)

## Collection / 轨迹采集

From the project root, `./n12 distill` accepts JSON or JSONL cases. The teacher calls tools against a replay snapshot. Only traces that pass validation are appended to the output. The `test` backend uses scripted responses; `local` and `deepseek` use a model.

在项目根目录运行 `./n12 distill`。输入为 JSON 或 JSONL 案例，教师调用工具读取回放快照。只有通过校验的轨迹才会追加到输出文件。`test` 使用固定回答，`local` 和 `deepseek` 调用模型。

```bash
uv sync --project platforms/jetson/agent_and_chat --frozen --group dev
./n12 distill --help
./n12 distill --backend test --input cases.jsonl --output outputs/teacher_preview.jsonl
```

## Dataset builds / 数据集构建

`./n12 build` reads the archived [teacher input](data/teacher_train.jsonl), not the output above. It rewrites v6 and the [base](../workstation/prompts/base.md) and [full](../workstation/prompts/prompt.md) prompts. Each split has equal numbers of single, parallel, conditional and no-tool cases. The builder checks group IDs, questions and snapshots across splits.

`./n12 build` 固定读取[归档轨迹](data/teacher_train.jsonl)，不会自动读取上面的输出。该命令重建 v6 并更新短提示和完整提示。各划分中单工具、并行、条件和无工具题数量相等，生成器检查跨集合重复的分组、问题和快照。

| Split / 划分 | Cases / 题数 | Contents / 内容 |
|---|---:|---|
| Train / 训练 | 1,600 | Full conversations and tool schemas / 完整对话和工具定义 |
| Validation / 验证 | 200 | Reference conversations for checkpoint selection / 用于选模的参考对话 |
| Test / 测试 | 400 | Reference answers outside the model input / 标准答案与模型输入分开 |

```bash
./n12 build
./n12 python platforms/data_generation/dataset_builders/build_branch_dataset.py
./n12 python platforms/data_generation/dataset_builders/build_balanced_dataset.py
```

Branch uses the v6 splits. Balanced uses the Branch validation and holdout data and checks for overlap with [closure](../../results/closure/blind.jsonl). The last command also writes [confirmation cases](../../results/e4/blind.jsonl) and their [manifest](../../results/e4/freeze.json).

Branch 依赖 v6。Balanced 读取 Branch 验证集和留出集，并检查与首次条件盲测集的重复。最后一条命令还会重写条件确认集及其清单。

The Frigg baseline receives all v6 splits. Jetson receives only validation, test and the manifest. / Frigg 基线接收完整 v6；Jetson 仅接收验证集、测试集和清单。

## Files / 文件索引

### `platforms/data_generation/`

| File / 文件 | English | 中文 |
|---|---|---|
| [teacher_distillation/](teacher_distillation) | Collect and validate teacher traces for supervised fine-tuning. | 从案例采集、校验并导出教师轨迹。 |
| [dataset_builders/](dataset_builders) | Build the main, Branch and Balanced splits from frozen inputs. | 从冻结输入生成主集、分支集、均衡集。 |
| [data/](data) | Archived teacher traces, splits and checksums. | 归档教师输入、数据划分与校验清单。 |
| [tests/](tests) | Offline checks for collection and dataset construction. | 用离线案例检查采集和生成流程。 |

### `platforms/data_generation/teacher_distillation/`

| File / 文件 | English | 中文 |
|---|---|---|
| [__init__.py](teacher_distillation/__init__.py) | Teacher distillation package. | 声明教师蒸馏包。 |
| [__main__.py](teacher_distillation/__main__.py) | Parse teacher, student and file options for ./n12 distill. | 解析 ./n12 distill 的输入、输出、教师后端与学生模型参数。 |
| [teacher_rollout.py](teacher_distillation/teacher_rollout.py) | Replay cases, replace the teacher prompt and append accepted examples to JSONL. | 读取案例，回放教师调用，把通过校验的轨迹换成学生短提示并追加到 JSONL。 |
| [validate_trajectory.py](teacher_distillation/validate_trajectory.py) | Check call order, arguments, citations and numbers in the summary. | 检查调用轮次、参数、证据引用和摘要中的数字，返回拒收原因。 |

### `platforms/data_generation/dataset_builders/`

| File / 文件 | English | 中文 |
|---|---|---|
| [build_main_dataset.py](dataset_builders/build_main_dataset.py) | Mix teacher and rule-based cases with equal quotas for four task types. | 混合教师轨迹和规则样本，按四类题目分配训练、验证和测试配额。 |
| [build_branch_dataset.py](dataset_builders/build_branch_dataset.py) | Pair stop and follow-up cases under the same question. | 同一问法生成停止和继续两种结果，保留原训练集作对照。 |
| [build_balanced_dataset.py](dataset_builders/build_balanced_dataset.py) | Balance wording and boundary cases; reserve 100 pairs for confirmation. | 均衡条件题句式与阈值附近的读数，另建 100 对独立确认题。 |
| [data_prep.py](dataset_builders/data_prep.py) | Define tool dependencies, snapshots and rules for reference diagnoses. | 定义工具依赖、模拟快照、诊断阈值与标准答案。 |

### `platforms/data_generation/tests/`

| File / 文件 | English | 中文 |
|---|---|---|
| [conftest.py](tests/conftest.py) | Set import paths and disable local .env files during tests. | 设置数据生成测试使用的模块搜索路径。 |
| [test_distillation_cli.py](tests/test_distillation_cli.py) | Test teacher collection arguments and file output. | 检查教师采集命令的参数和文件输出。 |
| [test_teacher_distillation.py](tests/test_teacher_distillation.py) | Check rejection rules and exported messages. | 检查哪些教师回答应被接受或拒绝，以及导出的消息格式。 |
| [test_main_dataset.py](tests/test_main_dataset.py) | Check splits, tool calls and scoring. | 检查主数据集划分、工具调用和评分规则。 |

### `platforms/data_generation/data/`

| File / 文件 | English | 中文 |
|---|---|---|
| [teacher_train.jsonl](data/teacher_train.jsonl) | Frozen teacher input for the main split. | 主集生成器使用的冻结教师轨迹。 |
| [v6/](data/v6) | Main training, validation and test splits. | 主集的训练、验证和测试划分。 |
| [conditional-v1/](data/conditional-v1) | Original and paired training sets plus a holdout. | Branch 的成对训练集、原始对照和留出集。 |
| [e4/](data/e4) | Balanced training and validation splits with task labels. | Balanced 的训练集、验证集和任务类型。 |

### `platforms/data_generation/data/v6/`

| File / 文件 | English | 中文 |
|---|---|---|
| [train.jsonl](data/v6/train.jsonl) | Conversations and tool definitions for supervised fine-tuning. | 供监督微调的对话与工具定义。 |
| [val.jsonl](data/v6/val.jsonl) | Validation cases for checkpoint selection. | 训练时选取检查点的参考案例。 |
| [test.jsonl](data/v6/test.jsonl) | Test cases with reference answers outside the input messages. | 主测试题；参考答案保存在对话之外。 |
| [manifest.json](data/v6/manifest.json) | File checksums for this dataset. | 记录数据文件的校验值。 |

### `platforms/data_generation/data/conditional-v1/`

| File / 文件 | English | 中文 |
|---|---|---|
| [holdout.jsonl](data/conditional-v1/holdout.jsonl) | Conditional pairs and independent parallel controls. | 成对条件题与独立并行对照题。 |
| [freeze.json](data/conditional-v1/freeze.json) | Checksums for both training variants and the holdout. | 固定原始、成对和留出数据的校验值。 |
| [original/](data/conditional-v1/original) | Unmodified training control. | 保留原始训练样本作为对照。 |
| [paired/](data/conditional-v1/paired) | Training split with paired conditional cases. | 以成对条件样本替换原来的条件题。 |

### `platforms/data_generation/data/conditional-v1/original/`

| File / 文件 | English | 中文 |
|---|---|---|
| [train.jsonl](data/conditional-v1/original/train.jsonl) | Conversations and tool definitions for supervised fine-tuning. | 供监督微调的对话与工具定义。 |
| [val.jsonl](data/conditional-v1/original/val.jsonl) | Validation cases for checkpoint selection. | 训练时选取检查点的参考案例。 |
| [manifest.json](data/conditional-v1/original/manifest.json) | File checksums for this dataset. | 记录数据文件的校验值。 |
| [roles.jsonl](data/conditional-v1/original/roles.jsonl) | Task type and group ID in training order. | 按训练样本顺序记录题型和分组。 |

### `platforms/data_generation/data/conditional-v1/paired/`

| File / 文件 | English | 中文 |
|---|---|---|
| [train.jsonl](data/conditional-v1/paired/train.jsonl) | Conversations and tool definitions for supervised fine-tuning. | 供监督微调的对话与工具定义。 |
| [val.jsonl](data/conditional-v1/paired/val.jsonl) | Validation cases for checkpoint selection. | 训练时选取检查点的参考案例。 |
| [manifest.json](data/conditional-v1/paired/manifest.json) | File checksums for this dataset. | 记录数据文件的校验值。 |
| [roles.jsonl](data/conditional-v1/paired/roles.jsonl) | Task type and group ID in training order. | 按训练样本顺序记录题型和分组。 |

### `platforms/data_generation/data/e4/`

| File / 文件 | English | 中文 |
|---|---|---|
| [train.jsonl](data/e4/train.jsonl) | Conversations and tool definitions for supervised fine-tuning. | 供监督微调的对话与工具定义。 |
| [val.jsonl](data/e4/val.jsonl) | Validation cases for checkpoint selection. | 训练时选取检查点的参考案例。 |
| [manifest.json](data/e4/manifest.json) | File checksums for this dataset. | 记录数据文件的校验值。 |
| [roles.jsonl](data/e4/roles.jsonl) | Task type and group ID in training order. | 按训练样本顺序记录题型和分组。 |
