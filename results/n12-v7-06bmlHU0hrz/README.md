# Qwen3-0.6B · Standard LoRA pilot / 加权微调先导实验

The run ID contains `v7`, but the dataset and scorer are v6. Frigg used BF16 on an RTX PRO 6000, with 1,600 training, 200 validation and 400 test cases. Evaluation used replayed observations, batches of 16, a six-call limit and no retries.

目录名含 `v7`，数据和评分器均为 v6。Frigg 在 RTX PRO 6000 上使用 BF16，训练、验证、测试各 1,600、200、400 题。评估使用工具回放，批量 16，最多调用六次工具，不重试。

## Checkpoints / 检查点

Every 94 steps, validation averaged plan accuracy and strict success within each task type, then weighted all four types equally. Steps 470 and 564 tied; the earlier checkpoint was retained.

每 94 步在完整验证集上评估。先平均每类的计划准确率与严格成功率，再对四类等权平均。第 470 和 564 步同分，保留第 470 步。

|Step / 步数|Plan / 计划|Strict / 严格通过|Score / 综合分|
|---:|---:|---:|---:|
|94|78%|70%|74%|
|188|89.5%|78%|83.75%|
|282|87.5%|74.5%|81%|
|376|88%|77%|82.5%|
|470|91.5%|81.5%|86.5%|
|564|90.5%|82.5%|86.5%|

[GPU log / 训练记录](logs/train_energy_summary.json) · [Pre-training validation / 微调前验证](val/logs/eval_summary.json)

| Phase / 阶段 | GPU J | GPU Wh |
|---|---:|---:|
| Full run including validation and merging / 含验证和合并 | 385,127 | 106.98 |
| Training only / 仅训练 | 263,442 | 73.18 |

## Test results / 测试结果

Minimal and LoRA use the same short prompt. The `Neither` variant omits the parallel and conditional routing rules. Timing covers batch generation. Energy per success includes failures. This pilot had no unweighted LoRA control.

Minimal 和 LoRA 共用短提示。Neither 删除并行和条件两条路由规则。计时覆盖题目参与的批量生成，每成功能耗包含失败题。该实验没有同尺寸未加权 LoRA 对照。

|Method / 方法|Sample-F1|Plan / 计划|Macro-F1|Strict / 严格通过|s/query 秒/题|J/query 焦耳/题|J/success 焦耳/成功|
|---|---:|---:|---:|---:|---:|---:|---:|
|Minimal|65.35%|43.50%|15.11%|2.00% (8/400)|2.192|49.05|2452.33|
|Neither|70.51%|48.00%|26.08%|19.75% (79/400)|2.533|70.65|357.73|
|LoRA + Minimal|92.56%|86.75%|85.95%|77.00% (308/400)|1.999|49.21|63.91|

| LoRA | Single / 单工具 | Parallel / 并行 | Conditional / 条件 | No tool / 无工具 |
|---|---:|---:|---:|---:|
| Strict / 严格通过 | 78/100 | 74/100 | 56/100 | 100/100 |

The archived scorer accepted two summaries that wrote MW instead of mW. Rejecting those summaries removes one pass each from Minimal and Neither; LoRA is unchanged.

归档评分器接受了两条把 mW 写成 MW 的摘要。若拒绝这类单位错误，Minimal 和 Neither 各少通过一题，LoRA 不变。

## Reproduction / 复现

[Standard LoRA script / 训练脚本](../../platforms/workstation/lora_training/train_by_variant/train_standard_lora.sh) · [Metric definitions / 指标定义](../../docs/reports/MAIN_METRICS.md)

The Frigg run directory contains `backbone/`, `v6/`, `prompts/` and `train_scripts/`. The shell script and dereferenced Python modules share `train_scripts/`.

Frigg 运行目录包含骨干模型、v6 数据、提示词和训练脚本。启动脚本与展开符号链接后的 Python 模块同放在 `train_scripts/`。

```bash
bash train_scripts/train_standard_lora.sh --small
```

- Qwen/Qwen3-0.6B: `c1899de289a04d12100db370d81485cdf75e47ca`
- `model.safetensors` SHA-256: `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`
- torch 2.14.1+cu130, transformers 5.24.1, peft 0.22.0, trl 1.18.2

Offline audit from the repository root / 在仓库根目录离线核验：

```sh
./n12 python analysis/frigg/audit.py results/n12-v7-06bmlHU0hrz --neither
./n12 python analysis/frigg/audit.py results/n12-v7-06bmlHU0hrz/val --neither --validation
```
