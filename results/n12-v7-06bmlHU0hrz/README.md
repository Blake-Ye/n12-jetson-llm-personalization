# Qwen3-0.6B · Standard LoRA pilot

The run ID contains `v7`, but the dataset and scorer are v6. Frigg used BF16 on an RTX PRO 6000, with 1,600 training, 200 validation and 400 test cases. Evaluation used replayed observations, batches of 16, a six-call limit and no retries.

## Checkpoints

Every 94 steps, validation averaged plan accuracy and strict success within each task type, then weighted all four types equally. Steps 470 and 564 tied; the earlier checkpoint was retained.

|Step|Plan|Strict|Score|
|---:|---:|---:|---:|
|94|78%|70%|74%|
|188|89.5%|78%|83.75%|
|282|87.5%|74.5%|81%|
|376|88%|77%|82.5%|
|470|91.5%|81.5%|86.5%|
|564|90.5%|82.5%|86.5%|

[GPU log](logs/train_energy_summary.json) · [Pre-training validation](val/logs/eval_summary.json)

| Phase | GPU J | GPU Wh |
|---|---:|---:|
| Full run including validation and merging | 385,127 | 106.98 |
| Training only | 263,442 | 73.18 |

## Test results

Minimal and LoRA use the same short prompt. The `Neither` variant omits the parallel and conditional routing rules. Timing covers batch generation. Energy per success includes failures. This pilot had no unweighted LoRA control.

|Method|Sample-F1|Plan|Macro-F1|Strict|s/query|J/query|J/success|
|---|---:|---:|---:|---:|---:|---:|---:|
|Minimal|65.35%|43.50%|15.11%|2.00% (8/400)|2.192|49.05|2452.33|
|Neither|70.51%|48.00%|26.08%|19.75% (79/400)|2.533|70.65|357.73|
|LoRA + Minimal|92.56%|86.75%|85.95%|77.00% (308/400)|1.999|49.21|63.91|

| LoRA | Single | Parallel | Conditional | No tool |
|---|---:|---:|---:|---:|
| Strict | 78/100 | 74/100 | 56/100 | 100/100 |

The archived scorer accepted two summaries that wrote MW instead of mW. Rejecting those summaries removes one pass each from Minimal and Neither; LoRA is unchanged.

## Reproduction

[Standard LoRA script](../../platforms/workstation/lora_training/train_by_variant/train_standard_lora.sh) · [Metric definitions](../../docs/reports/MAIN_METRICS.md)

The Frigg run directory contains `backbone/`, `v6/`, `prompts/` and `train_scripts/`. The shell script and dereferenced Python modules share `train_scripts/`.

```bash
bash train_scripts/train_standard_lora.sh --small
```

- Qwen/Qwen3-0.6B: `c1899de289a04d12100db370d81485cdf75e47ca`
- `model.safetensors` SHA-256: `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`
- torch 2.14.1+cu130, transformers 5.24.1, peft 0.22.0, trl 1.18.2

Offline audit from the repository root:

```sh
./n12 python analysis/frigg/audit.py results/n12-v7-06bmlHU0hrz --neither
./n12 python analysis/frigg/audit.py results/n12-v7-06bmlHU0hrz/val --neither --validation
```
