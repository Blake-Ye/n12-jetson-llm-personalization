# 教师蒸馏与数据集生成

[项目首页](../../README.zh-CN.md) · [Frigg 训练与量化](../workstation/README.md) · [Jetson 部署](../jetson/README.md)

在仓库根目录执行下列命令。首次使用时，在 [Agent 子模块](../jetson/agent_and_chat/) 中运行 `uv sync --frozen --group dev`。生成脚本复用该环境、工具定义和软件回放接口，生成数据无需登录 Frigg 或 Jetson。

## 文件速查

### `platforms/data_generation/`

| 文件 | 用途 |
|---|---|
| [teacher_distillation/](teacher_distillation) | 从案例采集、校验并导出教师轨迹。 |
| [dataset_builders/](dataset_builders) | 从冻结输入生成主集、分支集、均衡集。 |
| [data/](data) | 归档教师输入、数据划分与校验清单。 |
| [tests/](tests) | 用离线案例检查采集和生成流程。 |

### `platforms/data_generation/teacher_distillation/`

| 文件 | 用途 |
|---|---|
| [__init__.py](teacher_distillation/__init__.py) | 声明教师蒸馏包。 |
| [__main__.py](teacher_distillation/__main__.py) | 解析 ./n12 distill 的输入、输出、教师后端与学生模型参数。 |
| [teacher_rollout.py](teacher_distillation/teacher_rollout.py) | 读取案例，回放教师调用，把通过校验的轨迹换成学生短提示并追加到 JSONL。 |
| [validate_trajectory.py](teacher_distillation/validate_trajectory.py) | 检查调用轮次、参数、证据引用和摘要中的数字，返回拒收原因。 |

### `platforms/data_generation/dataset_builders/`

| 文件 | 用途 |
|---|---|
| [build_main_dataset.py](dataset_builders/build_main_dataset.py) | 混合教师轨迹和规则样本，按四类题目分配训练、验证和测试配额。 |
| [build_branch_dataset.py](dataset_builders/build_branch_dataset.py) | 同一问法生成停止和继续两种结果，保留原训练集作对照。 |
| [build_balanced_dataset.py](dataset_builders/build_balanced_dataset.py) | 均衡条件题句式与阈值附近的读数，另建 100 对独立确认题。 |
| [data_prep.py](dataset_builders/data_prep.py) | 定义工具依赖、模拟快照、诊断阈值与标准答案。 |

### `platforms/data_generation/tests/`

| 文件 | 用途 |
|---|---|
| [conftest.py](tests/conftest.py) | 设置数据生成测试使用的模块搜索路径。 |
| [test_distillation_cli.py](tests/test_distillation_cli.py) | 检查教师采集命令的参数和文件输出。 |
| [test_teacher_distillation.py](tests/test_teacher_distillation.py) | 检查哪些教师回答应被接受或拒绝，以及导出的消息格式。 |
| [test_main_dataset.py](tests/test_main_dataset.py) | 检查主数据集划分、工具调用和评分规则。 |

## 数据文件速查

### `platforms/data_generation/data/`

| 文件 | 用途 |
|---|---|
| [teacher_train.jsonl](data/teacher_train.jsonl) | 主集生成器使用的冻结教师轨迹。 |
| [v6/](data/v6) | 主集的训练、验证和测试划分。 |
| [conditional-v1/](data/conditional-v1) | Branch 的成对训练集、原始对照和留出集。 |
| [e4/](data/e4) | Balanced 的训练集、验证集和任务类型。 |

### `platforms/data_generation/data/v6/`

| 文件 | 用途 |
|---|---|
| [train.jsonl](data/v6/train.jsonl) | 供监督微调的对话与工具定义。 |
| [val.jsonl](data/v6/val.jsonl) | 训练时选取检查点的参考案例。 |
| [test.jsonl](data/v6/test.jsonl) | 主测试题；参考答案保存在对话之外。 |
| [manifest.json](data/v6/manifest.json) | 记录数据文件的校验值。 |

### `platforms/data_generation/data/conditional-v1/`

| 文件 | 用途 |
|---|---|
| [holdout.jsonl](data/conditional-v1/holdout.jsonl) | 成对条件题与独立并行对照题。 |
| [freeze.json](data/conditional-v1/freeze.json) | 固定原始、成对和留出数据的校验值。 |
| [original/](data/conditional-v1/original) | 保留原始训练样本作为对照。 |
| [paired/](data/conditional-v1/paired) | 以成对条件样本替换原来的条件题。 |

### `platforms/data_generation/data/conditional-v1/original/`

| 文件 | 用途 |
|---|---|
| [train.jsonl](data/conditional-v1/original/train.jsonl) | 供监督微调的对话与工具定义。 |
| [val.jsonl](data/conditional-v1/original/val.jsonl) | 训练时选取检查点的参考案例。 |
| [manifest.json](data/conditional-v1/original/manifest.json) | 记录数据文件的校验值。 |
| [roles.jsonl](data/conditional-v1/original/roles.jsonl) | 按训练样本顺序记录题型和分组。 |

### `platforms/data_generation/data/conditional-v1/paired/`

| 文件 | 用途 |
|---|---|
| [train.jsonl](data/conditional-v1/paired/train.jsonl) | 供监督微调的对话与工具定义。 |
| [val.jsonl](data/conditional-v1/paired/val.jsonl) | 训练时选取检查点的参考案例。 |
| [manifest.json](data/conditional-v1/paired/manifest.json) | 记录数据文件的校验值。 |
| [roles.jsonl](data/conditional-v1/paired/roles.jsonl) | 按训练样本顺序记录题型和分组。 |

### `platforms/data_generation/data/e4/`

| 文件 | 用途 |
|---|---|
| [train.jsonl](data/e4/train.jsonl) | 供监督微调的对话与工具定义。 |
| [val.jsonl](data/e4/val.jsonl) | 训练时选取检查点的参考案例。 |
| [manifest.json](data/e4/manifest.json) | 记录数据文件的校验值。 |
| [roles.jsonl](data/e4/roles.jsonl) | 按训练样本顺序记录题型和分组。 |

## 采集教师轨迹

在项目根目录运行 `./n12 distill --help` 查看教师采集参数。输入为 JSON 或 JSONL 案例。下面的示例使用离线测试后端，只检查流程：

~~~bash
./n12 distill --backend test --input cases.jsonl --output outputs/teacher_preview.jsonl
~~~

将 `cases.jsonl` 换成自己的案例路径。正式采集时选择 `--backend local` 或 `--backend deepseek`。通过校验的样本会追加到输出文件；新实验请单独命名。原来的 `--distill-input` 和 `--distill-output` 也是有效参数。

`./n12 build` 独立读取已归档的 [teacher_train.jsonl](data/teacher_train.jsonl)，不会调用教师模型，也不会自动使用上面示例的输出。

## 从归档轨迹重建 v6

在仓库根目录执行。已归档的数据可以直接读取。只有修改生成规则后才需要重建。

~~~bash
./n12 test
./n12 build
~~~

[build_main_dataset.py](dataset_builders/build_main_dataset.py) 从本地教师轨迹与规则样本构建 [主数据集](data/v6/manifest.json)。训练、验证、测试分别有 1,600、200、400 条，四种题型等量。生成器检查场景、问题和完整快照跨集合重复。测试题的 gold_diagnosis 仅供评分，不能放入模型输入。

主数据集写入 [data/v6/](data/v6/)，同时更新仓库中 [base.md](../workstation/prompts/base.md) 和 [prompt.md](../workstation/prompts/prompt.md)。`./n12 build` 只重建 v6。

## 重建 Branch 和 Balanced

需要重新生成这两组数据时，先准备好 v6，再按顺序执行。Balanced 会读取 Branch 的验证集和留出集，并使用 `results/closure/blind.jsonl` 检查重复样本。

~~~bash
./n12 python platforms/data_generation/dataset_builders/build_branch_dataset.py
./n12 python platforms/data_generation/dataset_builders/build_balanced_dataset.py
~~~

Branch 写入 [data/conditional-v1/](data/conditional-v1/)，Balanced 写入 [data/e4/](data/e4/)。第二条命令还会重写 `results/e4/blind.jsonl` 和 `results/e4/freeze.json`。只核验已归档的结果时，运行 `./n12 verify-report` 即可。

## 数据发往哪里

- [Frigg 基线脚本](../workstation/run_frigg_jobs.sh) 将 v6 目录复制到工作站的实验目录，用于训练和评估。
- [Jetson 部署脚本](../jetson/deploy.sh) 只从 v6 同步 `val.jsonl`、`test.jsonl` 和 `manifest.json` 到板端的 `~/projects/N12/data/v6/`。教师轨迹和训练集留在板外。
