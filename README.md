# N12: Energy-Efficient LLM Personalization on Jetson Orin Nano

English | [简体中文](README.zh-CN.md) | [Code walkthrough](README.zh-CN.md#代码讲解)

Code, experiment logs, and paper for Embedded Systems Project N12. We deploy a read-only system diagnostic agent based on Qwen3 (0.6B, 1.7B, 4B) on an 8 GB NVIDIA Jetson Orin Nano (15 W mode) and compare prompt engineering against LoRA fine-tuning across 4-bit (`Q4_K_M`) and 8-bit (`Q8_0`) GGUF weights. Training and prompt ablations run on an RTX PRO 6000 workstation (`Frigg`); latency, memory headroom, and whole-board `VDD_IN` energy are measured on the Jetson.

Paper: [N12_paper.pdf](report/paper/N12_paper.pdf) | All 30 board runs: [overview.md](results/closure/overview.md) | 4-bit vs. 8-bit: [8bit.md](results/closure/8bit.md) | Payback calculator: [n12-energy.html](docs/n12-energy.html)

## Main Results

Board measurements cover 12,000 main-test runs (30 configs x 400 cases, 100 cases per task type), 2,800 evaluations on a separate 200-case conditional confirmation set (14 LoRA configs), and 180 live fault-injection trials. Below is a slice of the 400-case main test comparing `Base`, the ablated `Prompt` baseline (selected from 14 validation variants, 5,600 runs), and `Balanced LoRA`:

| Model | Method (Weight) | Strict /400 | Conditional /100 | Avg Latency | Energy / Success | Mem-Growth /22 |
|---|---|---:|---:|---:|---:|---:|
| 0.6B | Base (4-bit) | 3.75% | 3% | 2.11 s | 528.35 J | 0/22 |
| 0.6B | Prompt (4-bit) | 12.75% | 6% | 2.36 s | 176.47 J | 0/22 |
| 0.6B | Balanced LoRA (4-bit) | 82.50% | 65% | 1.75 s | 19.80 J | 1/22 |
| 0.6B | Balanced LoRA (8-bit) | 91.75% | 83% | 1.60 s | 18.50 J | 10/22 |
| 1.7B | Base (4-bit) | 5.00% | 0% | 3.36 s | 732.63 J | 0/22 |
| 1.7B | Prompt (4-bit) | 39.00% | 5% | 3.25 s | 90.97 J | 10/22 |
| 1.7B | Balanced LoRA (4-bit) | 89.00% | 72% | 2.95 s | 36.07 J | 15/22 |
| 1.7B | Balanced LoRA (8-bit) | 93.75% | 89% | 3.39 s | 42.54 J | 20/22 |
| 4B | Base (4-bit) | 23.50% | 11% | 7.22 s | 334.44 J | 1/22 |
| 4B | Prompt (4-bit) | 46.00% | 4% | 7.59 s | 179.67 J | 13/22 |
| 4B | Balanced LoRA (4-bit) | 96.50% | 97% | 6.76 s | 76.04 J | 19/22 |
| 4B | Balanced LoRA (8-bit) | 95.75% | 95% | 7.40 s | 92.71 J | 15/22 |

All 30 configs (including `Base` 8-bit, `Prompt` 8-bit, `Standard LoRA`, and `Branch LoRA`) are in [overview.md](results/closure/overview.md) and [precision.csv](results/closure/precision.csv). Paired 4-bit/8-bit bootstrap CIs are in [precision_delta.csv](results/closure/precision_delta.csv). The separate 100-pair conditional confirmation set (run on 14 LoRA configs only, not `Base` or `Prompt`) is in [precision_condition.csv](results/closure/precision_condition.csv), where 8-bit lifts paired strict success from 47/100 to 57/100 on 0.6B Balanced, 36/100 to 72/100 on 1.7B Balanced, and 81/100 to 83/100 on 4B Balanced.

Key takeaways:

1. **Prompt vs. LoRA:** Even after 14 prompt ablations (5,600 validation runs), strict success across the six prompt runs stays at 12.75% to 46.00% (4% to 6% on conditional tasks at 4-bit). LoRA adds 42.00 to 74.50 percentage points on the same backbones, which makes smaller models viable replacements for 4B.
2. **4-bit vs. 8-bit across scales:** Quantization behaves differently at each size. At 0.6B, 8-bit improves both accuracy (82.50% to 91.75%) and matched-trajectory decode speed (+11.3%). At 1.7B, 8-bit slows decoding by 12.4%, but doubles paired conditional success (36/100 to 72/100) and outperforms 4B 4-bit under a 10 s deadline (93.75% vs. 77.25%). At 4B, 4-bit is already the peak (96.50%); 8-bit slows decoding by 10.9%, adds no accuracy for Balanced LoRA (95.75%), and pushes available RAM down to 710 to 778 MiB.
3. **KV prefix caching and energy payback:** With warm cross-request prefix caching in `llama.cpp`, long prompts are mostly cached, so shortening the prompt on the same model barely saves per-request energy. Same-size, same-precision Balanced LoRA needs 44,566 to 131,222 requests to amortize workstation GPU training energy, and moving 1.7B or 4B from 4-bit Prompt to 8-bit Balanced LoRA increases average energy per request. Real payback comes from cross-size downsizing: replacing 4B Prompt with 0.6B or 1.7B 8-bit Balanced LoRA amortizes training in 4,641 to 10,346 requests.

## Quick Start

```bash
git clone --recursive https://github.com/Blake-Ye/n12-jetson-llm-personalization.git
cd n12-jetson-llm-personalization

# Browse layout and board summary (no Python needed)
./n12 map
./n12 summary

# Run unit tests and re-verify tables from raw logs
(cd platforms/jetson/agent_and_chat && uv sync --frozen --group dev)
./n12 test
./n12 verify-report
```

Run `./n12 report` to regenerate `results/closure/` tables, `./n12 paper` to rebuild figures and `report/paper/N12_paper.pdf`, and `./n12 help` for all commands. Model weights are not stored in Git; see [docs/reproduction.md](docs/reproduction.md) for training, GGUF quantization, and Jetson deployment.

## Experiment workflow

| Stage | Tasks | Data and models |
|---|---|---|
| [Data generation](platforms/data_generation/README.md) | Collect and validate teacher trajectories; build the v6, Branch and Balanced datasets | Store the datasets in `platforms/data_generation/data/` |
| [Frigg workstation](platforms/workstation/README.md) | Train LoRA adapters, run prompt ablations, evaluate models and quantize to GGUF | Use the frozen splits and export models for Jetson |
| [Jetson Orin Nano](platforms/jetson/README.md) | Run the diagnostic agent and English chat interface; measure latency, memory and board energy | Receive only the validation split, test split and manifest from v6 |

From the repository root, run `./n12 distill --help` for teacher collection options. `./n12 build` rebuilds the main v6 dataset offline from archived teacher trajectories without connecting to Frigg or Jetson. To check the paper results against the logs, run `./n12 verify-report` directly.

## Jetson terminal

On an [already deployed Orin](platforms/jetson/README.md), run the following **on the board**. The launcher checks the local service on port 18080 and reads the actual GGUF path.

```bash
cd ~/projects/N12
./chat status
./chat models
./chat
```

Ask `how many tools do you have?` or type `/tools` to see all six tools and any missing targets. Try `Check GPU load and power.` for a live reading. Use `/last` for evidence, `/again` for a fresh measurement and `/quit` to leave. The English chat window shows tool calls, arguments, results and evidence IDs by round. Use `/chain` to review them without rerunning, or `/trace off` to hide them. Open `/models` (or `./chat models` in the shell), use ↑/↓ or PgUp/PgDn, or type the full ID. Enter applies and Esc cancels. `./chat list` shows all 27 presets and any unconfigured GGUF files. See the [model catalog](platforms/jetson/README.md#对话和模型切换) for Branch, Standard and Base variants. For example, `/m 11` selects 1.7B Branch Q8. Shortcuts include `/m 1` (0.6B Q8), `/m 2` (1.7B Q8) or `/m 3` (4B Q4) inside the window, or `./chat use 2` from the shell. These are Balanced LoRA presets; the files must already be installed. Switching restarts the project’s idle model server and affects all clients.

## Repository Layout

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

Use `./n12 map n12_chat` or `./n12 map platforms/workstation/lora_training` to see each file and its role. The descriptions come from the directory READMEs.

Open [N12.code-workspace](N12.code-workspace) in VS Code for a compact view. Expand a main file to see its helpers. Open the repository folder directly for the full tree, including tests, shared links and archived runs.

## Documentation

- Prompt ablation design and validation logs: [docs/reports/ABLATION.md](docs/reports/ABLATION.md), [validation.md](results/n12-v6-ablcJ4g5R3I/validation.md)
- Teacher distillation and dataset generation: [platforms/data_generation/README.md](platforms/data_generation/README.md)
- Frigg workstation training and energy logs: [platforms/workstation/README.md](platforms/workstation/README.md), [training.csv](results/closure/training.csv)
- Jetson deployment and precision protocol: [platforms/jetson/README.md](platforms/jetson/README.md), [docs/precision.md](docs/precision.md)
- Audit scripts, live trials, and cache logs: [analysis/README.md](analysis/README.md), [results/README.md](results/README.md), [live.csv](results/closure/live.csv), [cache.csv](results/closure/cache.csv), [4bit.md](results/closure/4bit.md)
- Paper sources and build notes: [report/README.md](report/README.md), [N12_paper.tex](report/paper/N12_paper.tex), [N12_paper-Overleaf.zip](report/paper/N12_paper-Overleaf.zip)
