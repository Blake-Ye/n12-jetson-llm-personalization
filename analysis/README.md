# Offline analysis

[Results](../results/README.md) · [Paper](../report/README.md)

From the repository root, `./n12 verify-report` computes the expected files in memory and compares them byte for byte with the archive. `./n12 report` writes the files. Neither command starts a model.

| Table | Description |
|---|---|
| [precision.csv](../results/closure/precision.csv) | 30 Jetson runs, 400 cases each. |
| [precision_delta.csv](../results/closure/precision_delta.csv) | Q8 minus Q4, paired by scenario group. |
| [by_task.csv](../results/closure/by_task.csv) | Four sets of 100 cases for each original board run. |
| [matched_precision.csv](../results/closure/matched_precision.csv) | Post hoc subset with matching responses and observations at every turn. |

## Files

### `analysis/`

| File | Description |
|---|---|
| [experiment_index.py](experiment_index.py) | Align cases, resample paired groups and build or check report tables. |
| [precision_study.py](precision_study.py) | Compare 30 quantization runs, 14 confirmation runs and hardware readings. |
| [energy_analysis.py](energy_analysis.py) | Compute energy by task and compare quantizations on matched traces. |
| [experiment_details.py](experiment_details.py) | Summarize training, generalization, valid live trials and errors. |
| [size_metrics.py](size_metrics.py) | Audit additional model sizes, repeat runs, thermals and cache behavior. |
| [weighted_report.py](weighted_report.py) | Replay baseline outputs and recompute energy and break-even counts. |
| [conditional_and_live_report.py](conditional_and_live_report.py) | Summarize conditional errors and live trials. |
| [balanced_lora_report.py](balanced_lora_report.py) | Compare Branch and Balanced training conditions and paired results. |

### `analysis/frigg/`

| File | Description |
|---|---|
| [audit.py](frigg/audit.py) | Replay workstation outputs and check GPU energy integration. |
| [analyze_ablation.py](frigg/analyze_ablation.py) | Summarize prompt variants on the validation set. |
| [compare_staged.py](frigg/compare_staged.py) | Compare staged routing with direct diagnosis. |
| [conditional_report.py](frigg/conditional_report.py) | Identify branching errors and quantization regressions. |
| [main_metrics.py](frigg/main_metrics.py) | Recompute the original workstation baselines. |
| [weighted_metrics.py](frigg/weighted_metrics.py) | Compare Standard LoRA with prompt baselines. |
| [metrics_notes.md](frigg/metrics_notes.md) | Definitions and scope of the historical metrics. |
