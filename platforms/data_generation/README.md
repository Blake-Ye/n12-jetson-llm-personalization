# Teacher distillation and datasets

[Project](../../README.md) · [Frigg](../workstation/README.md) · [Jetson](../jetson/README.md)

## Collection

From the project root, `./n12 distill` accepts JSON or JSONL cases. The teacher calls tools against a replay snapshot. Only traces that pass validation are appended to the output. The `test` backend uses scripted responses; `local` and `deepseek` use a model.

```bash
uv sync --project platforms/jetson/agent_and_chat --frozen --group dev
./n12 distill --help
./n12 distill --backend test --input cases.jsonl --output outputs/teacher_preview.jsonl
```

## Dataset builds

`./n12 build` reads the archived [teacher input](data/teacher_train.jsonl), not the output above. It rewrites v6 and the [base](../workstation/prompts/base.md) and [full](../workstation/prompts/prompt.md) prompts. Each split has equal numbers of single, parallel, conditional and no-tool cases. The builder checks group IDs, questions and snapshots across splits.

| Split | Cases | Contents |
|---|---:|---|
| Train | 1,600 | Full conversations and tool schemas |
| Validation | 200 | Reference conversations for checkpoint selection |
| Test | 400 | Reference answers outside the model input |

```bash
./n12 build
./n12 python platforms/data_generation/dataset_builders/build_branch_dataset.py
./n12 python platforms/data_generation/dataset_builders/build_balanced_dataset.py
```

Branch uses the v6 splits. Balanced uses the Branch validation and holdout data and checks for overlap with [closure](../../results/closure/blind.jsonl). The last command also writes [confirmation cases](../../results/e4/blind.jsonl) and their [manifest](../../results/e4/freeze.json).

The Frigg baseline receives all v6 splits. Jetson receives only validation, test and the manifest.

## Files

### `platforms/data_generation/`

| File | Description |
|---|---|
| [teacher_distillation/](teacher_distillation) | Collect and validate teacher traces for supervised fine-tuning. |
| [dataset_builders/](dataset_builders) | Build the main, Branch and Balanced splits from frozen inputs. |
| [data/](data) | Archived teacher traces, splits and checksums. |
| [tests/](tests) | Offline checks for collection and dataset construction. |

### `platforms/data_generation/teacher_distillation/`

| File | Description |
|---|---|
| [__init__.py](teacher_distillation/__init__.py) | Teacher distillation package. |
| [__main__.py](teacher_distillation/__main__.py) | Parse teacher, student and file options for ./n12 distill. |
| [teacher_rollout.py](teacher_distillation/teacher_rollout.py) | Replay cases, replace the teacher prompt and append accepted examples to JSONL. |
| [validate_trajectory.py](teacher_distillation/validate_trajectory.py) | Check call order, arguments, citations and numbers in the summary. |

### `platforms/data_generation/dataset_builders/`

| File | Description |
|---|---|
| [build_main_dataset.py](dataset_builders/build_main_dataset.py) | Mix teacher and rule-based cases with equal quotas for four task types. |
| [build_branch_dataset.py](dataset_builders/build_branch_dataset.py) | Pair stop and follow-up cases under the same question. |
| [build_balanced_dataset.py](dataset_builders/build_balanced_dataset.py) | Balance wording and boundary cases; reserve 100 pairs for confirmation. |
| [data_prep.py](dataset_builders/data_prep.py) | Define tool dependencies, snapshots and rules for reference diagnoses. |

### `platforms/data_generation/tests/`

| File | Description |
|---|---|
| [conftest.py](tests/conftest.py) | Set import paths and disable local .env files during tests. |
| [test_distillation_cli.py](tests/test_distillation_cli.py) | Test teacher collection arguments and file output. |
| [test_teacher_distillation.py](tests/test_teacher_distillation.py) | Check rejection rules and exported messages. |
| [test_main_dataset.py](tests/test_main_dataset.py) | Check splits, tool calls and scoring. |

### `platforms/data_generation/data/`

| File | Description |
|---|---|
| [teacher_train.jsonl](data/teacher_train.jsonl) | Frozen teacher input for the main split. |
| [v6/](data/v6) | Main training, validation and test splits. |
| [conditional-v1/](data/conditional-v1) | Original and paired training sets plus a holdout. |
| [e4/](data/e4) | Balanced training and validation splits with task labels. |

### `platforms/data_generation/data/v6/`

| File | Description |
|---|---|
| [train.jsonl](data/v6/train.jsonl) | Conversations and tool definitions for supervised fine-tuning. |
| [val.jsonl](data/v6/val.jsonl) | Validation cases for checkpoint selection. |
| [test.jsonl](data/v6/test.jsonl) | Test cases with reference answers outside the input messages. |
| [manifest.json](data/v6/manifest.json) | File checksums for this dataset. |

### `platforms/data_generation/data/conditional-v1/`

| File | Description |
|---|---|
| [holdout.jsonl](data/conditional-v1/holdout.jsonl) | Conditional pairs and independent parallel controls. |
| [freeze.json](data/conditional-v1/freeze.json) | Checksums for both training variants and the holdout. |
| [original/](data/conditional-v1/original) | Unmodified training control. |
| [paired/](data/conditional-v1/paired) | Training split with paired conditional cases. |

### `platforms/data_generation/data/conditional-v1/original/`

| File | Description |
|---|---|
| [train.jsonl](data/conditional-v1/original/train.jsonl) | Conversations and tool definitions for supervised fine-tuning. |
| [val.jsonl](data/conditional-v1/original/val.jsonl) | Validation cases for checkpoint selection. |
| [manifest.json](data/conditional-v1/original/manifest.json) | File checksums for this dataset. |
| [roles.jsonl](data/conditional-v1/original/roles.jsonl) | Task type and group ID in training order. |

### `platforms/data_generation/data/conditional-v1/paired/`

| File | Description |
|---|---|
| [train.jsonl](data/conditional-v1/paired/train.jsonl) | Conversations and tool definitions for supervised fine-tuning. |
| [val.jsonl](data/conditional-v1/paired/val.jsonl) | Validation cases for checkpoint selection. |
| [manifest.json](data/conditional-v1/paired/manifest.json) | File checksums for this dataset. |
| [roles.jsonl](data/conditional-v1/paired/roles.jsonl) | Task type and group ID in training order. |

### `platforms/data_generation/data/e4/`

| File | Description |
|---|---|
| [train.jsonl](data/e4/train.jsonl) | Conversations and tool definitions for supervised fine-tuning. |
| [val.jsonl](data/e4/val.jsonl) | Validation cases for checkpoint selection. |
| [manifest.json](data/e4/manifest.json) | File checksums for this dataset. |
| [roles.jsonl](data/e4/roles.jsonl) | Task type and group ID in training order. |
