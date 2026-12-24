# Frigg · LoRA training and evaluation

[Datasets](../data_generation/README.md) · [Jetson](../jetson/README.md) · [GPU energy](../../results/closure/training.csv)

## Workstation

Frigg runs training, validation and GGUF conversion on an RTX PRO 6000. The [environment files](frigg/) belong in `~/projects/Lora_Training` on the workstation. Model weights must already be available for offline runs.

```bash
cd ~/projects/Lora_Training
uv sync --frozen
mkdir -p outputs
nvidia-smi
```

From the project root, `./n12 run` starts the original 1.7B baseline via SSH. `./n12 train`, `./n12 eval ID` and `./n12 collect ID` run the individual stages. The runner copies v6 and prompts, follows the [Python symlinks](train_scripts/) and places launch scripts beside the modules in the remote `train_scripts/` directory.

## Experiments

| Method | Description |
|---|---|
| Base, Prompt | Same weights, different instructions: [base](prompts/base.md) and [neither](prompts/neither.md). |
| Standard LoRA | Weight tool names, arguments, status and action. `--small` uses 8 × 2 instead of 2 × 8. |
| Branch LoRA | Combine paired stop/continue examples with extra weight on branch decisions. |
| Balanced LoRA | Balance conditional wording and standardize teacher summaries. |

Variant scripts require their own datasets, backbones and conversion tools. The [multi-size runs](../../results/sizes-v1/design.md) use relative paths from the archived Frigg workspace.

## Training and scoring

| Source | Description |
|---|---|
| [data_prep:50](../data_generation/dataset_builders/data_prep.py#L50) · [data_prep:193](../data_generation/dataset_builders/data_prep.py#L193) · [data_prep:353](../data_generation/dataset_builders/data_prep.py#L353) | Reference rules use the observations returned by each probe. |
| [train_lora:45](lora_training/train_lora.py#L45) · [train_lora:159](lora_training/train_lora.py#L159) · [train_lora:206](lora_training/train_lora.py#L206) | Each assistant turn becomes one example with the preceding messages as context. |
| [train_lora:291](lora_training/train_lora.py#L291) · [train_lora:315](lora_training/train_lora.py#L315) | Mask the prefix and tokens after EOS with `-100`. Align field weights with token offsets. |
| [decision_loss:8](lora_training/decision_loss.py#L8) · [decision_loss:25](lora_training/decision_loss.py#L25) · [decision_loss:36](lora_training/decision_loss.py#L36) | Token weights: 1 by default, 1.5 for tool tags, 2 for decision fields and up to 3 for branch decisions. Overlaps take the maximum. |
| [train_lora:346](lora_training/train_lora.py#L346) · [train_lora:419](lora_training/train_lora.py#L419) · [train_lora:491](lora_training/train_lora.py#L491) · [train_lora:505](lora_training/train_lora.py#L505) · [train_lora:555](lora_training/train_lora.py#L555) | Average plan accuracy and strict success within each task type, then average across types for checkpoint selection. |
| [train_lora:81](lora_training/train_lora.py#L81) · [energy_monitor:93](lora_training/energy_monitor.py#L93) · [energy_monitor:253](lora_training/energy_monitor.py#L253) · [energy_monitor:14](lora_training/energy_monitor.py#L14) | Integrate GPU power by phase. Net energy subtracts idle power times duration, with a floor of zero. |
| [ablation:6](model_evaluation/ablation.py#L6) · [ablation:54](model_evaluation/ablation.py#L54) · [ablation:77](model_evaluation/ablation.py#L77) · [ablation:88](model_evaluation/ablation.py#L88) | Vary prompt rules and examples on the validation split. |
| [paper_prompts:24](model_evaluation/paper_prompts.py#L24) · [paper_prompts:43](model_evaluation/paper_prompts.py#L43) · [paper_prompts:57](model_evaluation/paper_prompts.py#L57) · [paper_prompts:104](model_evaluation/paper_prompts.py#L104) | Render and parse alternative function-calling formats. |
| [eval_sft:187](model_evaluation/eval_sft.py#L187) · [eval_sft:649](model_evaluation/eval_sft.py#L649) · [eval_sft:698](model_evaluation/eval_sft.py#L698) · [eval_sft:1014](model_evaluation/eval_sft.py#L1014) · [eval_sft:1202](model_evaluation/eval_sft.py#L1202) | Parse each turn, execute requested tools and return observations to the model until a final response or budget limit. |
| [plan:13](https://github.com/Blake-Ye/n12-jetson-agent/blob/8bb3749d6ec978e3c83a83dc9a71a69c9df3091f/n12_agent/plan.py#L13) · [plan:28](https://github.com/Blake-Ye/n12-jetson-agent/blob/8bb3749d6ec978e3c83a83dc9a71a69c9df3091f/n12_agent/plan.py#L28) · [plan:45](https://github.com/Blake-Ye/n12-jetson-agent/blob/8bb3749d6ec978e3c83a83dc9a71a69c9df3091f/n12_agent/plan.py#L45) | Match normalized arguments and call counts. Check stages for dependencies or explicit parallel requests. |
| [plan:70](https://github.com/Blake-Ye/n12-jetson-agent/blob/8bb3749d6ec978e3c83a83dc9a71a69c9df3091f/n12_agent/plan.py#L70) · [plan:81](https://github.com/Blake-Ye/n12-jetson-agent/blob/8bb3749d6ec978e3c83a83dc9a71a69c9df3091f/n12_agent/plan.py#L81) · [eval_sft:793](model_evaluation/eval_sft.py#L793) · [eval_sft:897](model_evaluation/eval_sft.py#L897) | Strict success requires the plan, raw JSON, status, action, evidence and summary to pass. |

## Files

### `platforms/workstation/`

| File | Description |
|---|---|
| [run_frigg_jobs.sh](run_frigg_jobs.sh) | Stage baseline inputs, run Frigg jobs and collect logs. |

### `platforms/workstation/lora_training/`

| File | Description |
|---|---|
| [train_lora.py](lora_training/train_lora.py) | Render assistant turns, train and select a checkpoint, then save the adapter and merged model. |
| [decision_loss.py](lora_training/decision_loss.py) | Weight decision tokens and compute cross-entropy. |
| [energy_monitor.py](lora_training/energy_monitor.py) | Sample GPU power by phase and calculate gross and idle-adjusted energy. |
| [ablation.py](lora_training/ablation.py) | Link to model_evaluation: Vary routing rules, examples and grounding instructions. |
| [data_prep.py](lora_training/data_prep.py) | Link to dataset_builders: Define tool dependencies, snapshots and rules for reference diagnoses. |
| [eval_sft.py](lora_training/eval_sft.py) | Link to model_evaluation: Replay tool calls turn by turn and score the plan and final diagnosis. |
| [paper_prompts.py](lora_training/paper_prompts.py) | Link to model_evaluation: Render and parse alternative function-calling formats. |
| [plan.py](lora_training/plan.py) | Link to n12_agent: Check calls, arguments, dependencies, evidence and summaries. |

### `platforms/workstation/lora_training/train_by_variant/`

| File | Description |
|---|---|
| [train_standard_lora.sh](lora_training/train_by_variant/train_standard_lora.sh) | Compare Standard LoRA with both prompt baselines. Use --small for 0.6B. |
| [train_branch_ablation.sh](lora_training/train_by_variant/train_branch_ablation.sh) | Isolate paired data, branch weighting and their combination. |
| [train_balanced_1_7b.sh](lora_training/train_by_variant/train_balanced_1_7b.sh) | Train 1.7B Balanced LoRA and export Q4 and Q8 from the same merged model. |
| [train_and_quantize_0_6b_4b.sh](lora_training/train_by_variant/train_and_quantize_0_6b_4b.sh) | Select the 0.6B or 4B backbone, dataset and quantization by run name. |

### `platforms/workstation/model_evaluation/`

| File | Description |
|---|---|
| [eval_sft.py](model_evaluation/eval_sft.py) | Replay tool calls turn by turn and score the plan and final diagnosis. |
| [ablation.py](model_evaluation/ablation.py) | Vary routing rules, examples and grounding instructions. |
| [paper_prompts.py](model_evaluation/paper_prompts.py) | Render and parse alternative function-calling formats. |
| [run_prompt_ablation.sh](model_evaluation/run_prompt_ablation.sh) | Compare prompt variants on the same validation split at 1.7B and 4B. |
| [data_prep.py](model_evaluation/data_prep.py) | Link to dataset_builders: Define tool dependencies, snapshots and rules for reference diagnoses. |
| [energy_monitor.py](model_evaluation/energy_monitor.py) | Link to lora_training: Sample GPU power by phase and calculate gross and idle-adjusted energy. |
| [plan.py](model_evaluation/plan.py) | Link to n12_agent: Check calls, arguments, dependencies, evidence and summaries. |

### `platforms/workstation/gguf_export/`

| File | Description |
|---|---|
| [export_q8.sh](gguf_export/export_q8.sh) | Quantize BF16 controls to Q8_0 and hash inputs and outputs. |

### `platforms/workstation/frigg/`

| File | Description |
|---|---|
| [pyproject.toml](frigg/pyproject.toml) | Training dependencies and supported Python versions. |
| [uv.lock](frigg/uv.lock) | Exact workstation package versions. |

### `platforms/workstation/prompts/`

| File | Description |
|---|---|
| [base.md](prompts/base.md) | Short prompt shared by Base and LoRA. |
| [prompt.md](prompts/prompt.md) | Full prompt with diagnostic rules and examples. |
| [neither.md](prompts/neither.md) | Paper Prompt baseline with both routing rules removed. |
| [compact.md](prompts/compact.md) | Shortened instructions for prompt-length comparisons. |
| [grounded.md](prompts/grounded.md) | Instructions that tie claims to observed values. |
| [router.md](prompts/router.md) | First stage: choose tools and arguments. |
| [diagnosis.md](prompts/diagnosis.md) | Second stage: interpret the returned evidence. |

### `platforms/workstation/tests/`

| File | Description |
|---|---|
| [test_training_and_replay_edges.py](tests/test_training_and_replay_edges.py) | Test parser boundaries, parallel scoring, masking and power sampling. |
| [test_experiment_index.py](tests/test_experiment_index.py) | Check report tables, links, deployment files and statistics. |
| [test_train_scripts.py](tests/test_train_scripts.py) | Test training inputs, loss weights, energy logs and replay scoring. |

### `platforms/workstation/train_scripts/`

| File | Description |
|---|---|
| [ablation.py](train_scripts/ablation.py) | Link to model_evaluation: Vary routing rules, examples and grounding instructions. |
| [data_prep.py](train_scripts/data_prep.py) | Link to dataset_builders: Define tool dependencies, snapshots and rules for reference diagnoses. |
| [decision_loss.py](train_scripts/decision_loss.py) | Link to lora_training: Weight decision tokens and compute cross-entropy. |
| [energy_monitor.py](train_scripts/energy_monitor.py) | Link to lora_training: Sample GPU power by phase and calculate gross and idle-adjusted energy. |
| [eval_sft.py](train_scripts/eval_sft.py) | Link to model_evaluation: Replay tool calls turn by turn and score the plan and final diagnosis. |
| [paper_prompts.py](train_scripts/paper_prompts.py) | Link to model_evaluation: Render and parse alternative function-calling formats. |
| [plan.py](train_scripts/plan.py) | Link to n12_agent: Check calls, arguments, dependencies, evidence and summaries. |
| [train_lora.py](train_scripts/train_lora.py) | Link to lora_training: Render assistant turns, train and select a checkpoint, then save the adapter and merged model. |
