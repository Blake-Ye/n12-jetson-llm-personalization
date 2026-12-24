# N12 · On-device diagnostics with Qwen3 on Jetson Orin Nano

English · [简体中文](README.zh-CN.md)

N12 uses six read-only tools to query system load, power, temperatures, services, processes and logs. The model chooses the calls and returns a diagnosis with evidence IDs. It can recommend an action but cannot execute it.

[Paper](report/paper/N12_paper.pdf) · [Results](results/README.md) · [Reproduction](docs/reproduction.md) · [Energy calculator](docs/n12-energy.html)

## Jetson measurements

The 8 GB Orin Nano ran in 15 W mode. Each of 30 configurations processed the same 400 cases, with 100 cases each for single, parallel, conditional and no-tool requests. Tool readings came from fixed snapshots. Latency and whole-board energy were measured on the device.

| Qwen3 | Weights | Base | Prompt | Balanced LoRA | LoRA s/query | LoRA J/success |
|---|---|---:|---:|---:|---:|---:|
| 0.6B | Q4_K_M | 15/400 | 51/400 | 330/400 | 1.75 | 19.80 |
| 0.6B | Q8_0 | 13/400 | 69/400 | 367/400 | 1.60 | 18.50 |
| 1.7B | Q4_K_M | 20/400 | 156/400 | 356/400 | 2.95 | 36.07 |
| 1.7B | Q8_0 | 51/400 | 162/400 | 375/400 | 3.39 | 42.54 |
| 4B | Q4_K_M | 94/400 | 184/400 | 386/400 | 6.76 | 76.04 |
| 4B | Q8_0 | 116/400 | 181/400 | 383/400 | 7.40 | 92.71 |

Counts are strict passes: the call plan, JSON format, status, action, citations and summary must all pass. Energy per success divides total `VDD_IN` energy, including failed requests, by strict passes. The last two columns refer to Balanced LoRA.

Base and Prompt share weights. The paper uses [neither.md](platforms/workstation/prompts/neither.md) for Prompt. Base and all LoRA variants use [base.md](platforms/workstation/prompts/base.md). Training and prompt selection used an RTX PRO 6000 workstation (Frigg).

[All 30 configurations](results/closure/precision.csv) · [Paired 95% intervals](results/closure/precision_delta.csv) · [Conditional pairs, 14 configurations](results/closure/precision_condition.csv) · [180 live trials](results/closure/live.csv)

## Local checks

```bash
git clone --recursive https://github.com/Blake-Ye/n12-jetson-llm-personalization.git
cd n12-jetson-llm-personalization
uv sync --project platforms/jetson/agent_and_chat --frozen --group dev
./n12 test
./n12 verify-report
```

`verify-report` recomputes the tables from archived logs without loading weights. `./n12 report` writes the results. `./n12 paper` checks the tables before rebuilding the [paper](report/README.md).

## Jetson CLI

On a [deployed board](platforms/jetson/README.md), the launcher connects to the shared local server on port 18080. GGUF weights are installed separately.

```bash
cd ~/projects/N12
./chat status
./chat list
./chat
```

`/tools` lists probes and missing settings. `/chain` replays the last call trace, `/last` includes the raw readings and `/again` reruns the question. `/models` selects an installed model. Changing weights restarts the shared server.

## Repository layout

```text
n12                                  CLI entry point (./n12 help)
platforms/data_generation/
  teacher_distillation/              Teacher rollouts, trajectory validation and SFT export
  dataset_builders/                  Build v6, Branch and Balanced datasets offline
  data/                              Teacher inputs, frozen splits and manifests
platforms/workstation/
  prompts/                           Reference prompts and ablation text
  lora_training/                     LoRA trainer, loss weights and GPU energy
    train_by_variant/                Standard, Branch, Balanced and multi-size runs
  model_evaluation/                  Replay scoring and prompt ablations
  gguf_export/                       Convert existing BF16 weights to Q8 GGUF
  frigg/                             Workstation environment and dependency lock
platforms/jetson/
  agent_and_chat/
    n12_agent/                       Diagnostic agent, tools, telemetry, schemas and scoring
    n12_chat/                        Chat session, terminal window, tool catalog and call trace
  chat                               Board launcher for ./chat
  service/                           Model switching, installation and llama-server startup
  runtime/                           Replay, energy measurement and hardware checks
  experiments/                       Precision, cache, conditional and live fault experiments
analysis/                            Offline aggregation and audit (experiment_index.py, precision_study.py)
  frigg/                             Workstation log audits
results/closure/                     Final tables (overview.md, precision.csv, precision_delta.csv)
report/paper/                        LaTeX source, figures, N12_paper.pdf, Overleaf archive
docs/                                reproduction.md, precision.md, reports/
```

`./n12 map` prints the directory tree. `./n12 map n12_chat` lists files and their purpose. Both commands use the terminal locale to select English or Chinese. [N12.code-workspace](N12.code-workspace) groups related files in VS Code.

[Dataset generation](platforms/data_generation/README.md) · [Training and scoring](platforms/workstation/README.md) · [Jetson](platforms/jetson/README.md) · [Analysis](analysis/README.md) · [Prompt ablations](docs/reports/ABLATION.md)
