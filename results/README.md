# Experiment records

[Jetson overview](closure/overview.md) · [Q4 vs Q8](closure/8bit.md) · [Q4 payback](closure/4bit.md) · [All runs](closure/README.md)

`precision.csv` contains the 30 configurations used for the paper’s Q4/Q8 comparison. `metrics.csv` includes earlier Q8 runs and workstation baselines. The two tables overlap. The `predictions` and `source` columns point to logs relative to the repository root.

| Study | Files |
|---|---|
| Precision | [30 configurations](closure/precision.csv) · [14 confirmation runs](closure/precision_condition.csv) · [Q8 logs](jetson-q8/) |
| Original runs | [Metrics](closure/metrics.csv) · [Paired intervals](closure/paired.csv) |
| Energy | [By task](closure/by_task.csv) · [Matched traces](closure/matched_precision.csv) |
| Conditional calls | [Generalization](closure/generalization.csv) · [Paired intervals](closure/conditional_paired.csv) · [Errors](closure/errors.csv) · [1.7B Branch Q8](closure/failures.csv) |
| Repeats and live trials | [Rounds](closure/rounds.csv) · [Variation](closure/spread.csv) · [Live trials](closure/live.csv) |
| Cache and hardware | [Cache](closure/cache.csv) · [Temperature and memory](closure/thermal.csv) |
| Training | [GPU energy](closure/training.csv) |
| Additional sizes | [Design](sizes-v1/design.md) · [Manifest](sizes-v1/freeze.json) · [Training](sizes-v1/training/) · [Test](sizes-v1/test/) · [Pairs](sizes-v1/confirmation/) · [Repeats](sizes-v1/repeat/) · [Live](sizes-v1/live/) · [Cache](sizes-v1/cache/) · [Thermals](sizes-v1/thermal/) · [Checksums](sizes-v1/checksums/) |
| 1.7B | [Balanced LoRA](e4/README.md) · [First blind set](closure/supplement.md) |
| Branch studies | [0.6B ablation](conditional-F95MKzQx/) · [Branch and quantization](follow-80G4wjLA/) · [Calibration](frigg-imatrix-06/) · [External control](flash-conditional/) |
| Baselines | [Jetson](orin-weighted-v6/) · [Frigg 0.6B](n12-v7-06bmlHU0hrz/) · [Frigg 1.7B](n12-weighted-17b8nkWam7F/) · [Frigg 4B](n12-weighted-4bB6mqWuig/) |
| Earlier studies | [Prompts](../docs/reports/PROMPT_RESEARCH.md) · [Cache](../docs/reports/PROMPT_CACHE.md) · [Metrics](../docs/reports/MAIN_METRICS.md) |

Run IDs match the archived logs. Model weights are stored separately. `./n12 verify-report` checks the tables offline; `./n12 report` regenerates them.
