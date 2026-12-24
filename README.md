# N12

On-device read-only system diagnostics with Qwen3 (0.6B, 1.7B, 4B) on an 8 GB NVIDIA Jetson Orin Nano (15 W). Compares prompt engineering against LoRA fine-tuning across 4-bit (`Q4_K_M`) and 8-bit (`Q8_0`) GGUF weights.

[Paper (PDF)](report/paper/N12_paper.pdf) · [Results](results/closure/overview.md) · [Reproduction](docs/reproduction.md) · [Energy Calculator](docs/n12-energy.html)

## Results (Jetson Orin Nano, 30 configurations)

Each row ran the same 400 test cases on Jetson in 15 W mode with fixed tool snapshots. `Tool F1` is tool-set sample F1, `Plan Acc` is exact tool-plan accuracy, `Diag F1` is diagnosis macro-F1, and `Strict Acc` requires the plan, JSON schema, status, action, evidence IDs, and summary to all pass. Energy is whole-board `VDD_IN` joules including failed requests.

| Model | Method | Weights | Tool F1 | Plan Acc | Diag F1 | Strict Acc | Latency | J/req | J/pass |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0.6B | Base | 4-bit | 48.62% | 27.75% | 7.89% | 3.75% | 2.11 s | 19.81 | 528.35 |
| 0.6B | Base | 8-bit | 71.12% | 50.00% | 11.97% | 3.25% | 2.01 s | 21.42 | 659.12 |
| 0.6B | Prompt | 4-bit | 64.49% | 39.25% | 24.09% | 12.75% | 2.36 s | 22.50 | 176.47 |
| 0.6B | Prompt | 8-bit | 72.22% | 48.75% | 24.96% | 17.25% | 1.95 s | 20.93 | 121.34 |
| 0.6B | Standard LoRA | 4-bit | 91.92% | 83.75% | 84.98% | 74.25% | 1.88 s | 17.64 | 23.76 |
| 0.6B | Standard LoRA | 8-bit | 93.73% | 87.25% | 86.31% | 77.50% | 1.77 s | 18.86 | 24.34 |
| 0.6B | Branch LoRA | 4-bit | 95.82% | 81.50% | 89.83% | 73.50% | 2.01 s | 18.82 | 25.60 |
| 0.6B | Branch LoRA | 8-bit | 97.25% | 91.50% | 90.90% | 83.00% | 1.75 s | 18.63 | 22.45 |
| 0.6B | Balanced LoRA | 4-bit | 96.54% | 88.00% | 81.79% | 82.50% | 1.75 s | 16.34 | 19.80 |
| 0.6B | Balanced LoRA | 8-bit | 98.00% | 95.25% | 90.80% | 91.75% | 1.60 s | 16.97 | 18.50 |
| 1.7B | Base | 4-bit | 91.84% | 71.00% | 34.23% | 5.00% | 3.36 s | 36.63 | 732.63 |
| 1.7B | Base | 8-bit | 92.64% | 73.75% | 26.18% | 12.75% | 4.01 s | 47.08 | 369.27 |
| 1.7B | Prompt | 4-bit | 93.03% | 73.75% | 56.00% | 39.00% | 3.25 s | 35.48 | 90.97 |
| 1.7B | Prompt | 8-bit | 91.47% | 71.50% | 53.77% | 40.50% | 4.25 s | 49.81 | 122.98 |
| 1.7B | Standard LoRA | 4-bit | 96.67% | 89.75% | 92.67% | 81.00% | 3.33 s | 36.39 | 44.92 |
| 1.7B | Standard LoRA | 8-bit | 98.79% | 93.50% | 94.90% | 85.25% | 3.85 s | 45.27 | 53.10 |
| 1.7B | Branch LoRA | 4-bit | 99.00% | 96.25% | 92.39% | 88.00% | 3.22 s | 35.20 | 40.00 |
| 1.7B | Branch LoRA | 8-bit | 99.50% | 98.25% | 93.63% | 89.25% | 3.71 s | 43.73 | 48.99 |
| 1.7B | Balanced LoRA | 4-bit | 98.35% | 92.75% | 92.01% | 89.00% | 2.95 s | 32.11 | 36.07 |
| 1.7B | Balanced LoRA | 8-bit | 99.75% | 97.25% | 94.95% | 93.75% | 3.39 s | 39.88 | 42.54 |
| 4B | Base | 4-bit | 86.46% | 72.25% | 31.11% | 23.50% | 7.22 s | 78.59 | 334.44 |
| 4B | Base | 8-bit | 80.21% | 68.75% | 31.97% | 29.00% | 7.74 s | 93.27 | 321.61 |
| 4B | Prompt | 4-bit | 95.03% | 72.50% | 71.72% | 46.00% | 7.59 s | 82.65 | 179.67 |
| 4B | Prompt | 8-bit | 93.79% | 71.25% | 72.90% | 45.25% | 8.09 s | 97.12 | 214.62 |
| 4B | Standard LoRA | 4-bit | 99.08% | 95.00% | 95.50% | 90.25% | 7.29 s | 79.18 | 87.74 |
| 4B | Standard LoRA | 8-bit | 99.67% | 98.00% | 94.50% | 92.25% | 7.94 s | 95.32 | 103.33 |
| 4B | Branch LoRA | 4-bit | 99.58% | 98.75% | 95.84% | 94.75% | 7.06 s | 76.78 | 81.04 |
| 4B | Branch LoRA | 8-bit | 99.67% | 99.00% | 96.11% | 96.25% | 7.78 s | 93.39 | 97.03 |
| 4B | Balanced LoRA | 4-bit | 99.75% | 99.25% | 95.20% | 96.50% | 6.76 s | 73.38 | 76.04 |
| 4B | Balanced LoRA | 8-bit | 99.58% | 98.75% | 93.70% | 95.75% | 7.40 s | 88.77 | 92.71 |

Raw CSVs: [precision.csv](results/closure/precision.csv) · [precision_delta.csv](results/closure/precision_delta.csv) · [precision_condition.csv](results/closure/precision_condition.csv) · [live.csv](results/closure/live.csv)

## Jetson Chat CLI

On a deployed board (`~/projects/N12`, see [Jetson guide](platforms/jetson/README.md)):

```bash
cd ~/projects/N12
./chat status              # check the active model on port 18080
./chat list                # list installed presets and GGUF files
./chat 2                   # switch to preset 2 (1.7B Balanced LoRA Q8) and open chat
./chat                     # open chat with the current model
```

| Command | Action |
|---|---|
| `./chat list` / `./chat status` | List model presets or inspect the active `llama-server` |
| `./chat use <id>` / `./chat <id>` | Switch preset (`1`: `0.6b-q8`, `2`: `1.7b-q8`, `3`: `4b-q4`) or switch and chat |
| `./chat --pid <PID> --health-port <PORT> --log-path <FILE>` | Bind target service probes (add `--plain` for line input) |
| `/models` / `/m <id\|shortcut>` | Switch model inside chat (restarts the shared server, e.g. `/m 1.7b-q8`) |
| `/tools` / `/status` | List the 6 read-only probes and check configured targets |
| `/chain` / `/last` / `/again` | Replay last call trace, view raw tool readings, or rerun the question |
| `/trace on` / `/trace off` | Show or hide per-round tool calls |
| `/clear` / `/quit` | Clear conversation history or exit |

## Local Verification & Structure

```bash
git clone --recursive https://github.com/Blake-Ye/n12-jetson-llm-personalization.git
cd n12-jetson-llm-personalization
uv sync --project platforms/jetson/agent_and_chat --frozen --group dev
./n12 test && ./n12 verify-report
```

Model weights are not stored in Git.

```text
n12                                   CLI entry point (./n12 help)
platforms/data_generation/            Dataset builders & teacher distillation
  dataset_builders/                   Offline v6, Branch, and Balanced split builders
  teacher_distillation/               Teacher rollouts and trajectory validation
platforms/workstation/                Prompt ablations, LoRA training, GGUF export
platforms/jetson/                     Board scripts, ./chat launcher, energy/live experiments
  agent_and_chat/                     Read-only diagnostic agent (n12_agent) and terminal UI (n12_chat)
analysis/                             Offline table generation and log verification
results/closure/                      Verified summary tables and CSVs
report/paper/                         LaTeX source, figures, and N12_paper.pdf
docs/                                 Reproduction guide and energy calculator
```

Run `./n12 map` for this layout or `./n12 map <folder>` for file descriptions.
