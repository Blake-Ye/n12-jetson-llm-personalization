# Qwen3-0.6B 加权 LoRA 先导实验

目录名含 v7，使用的数据、工具和评分均为原版 v6。训练 1,600 条，验证 200 条，测试 400 条。Frigg RTX PRO 6000 Blackwell，BF16，推理批量 16，最多 6 次工具调用，零重试。模拟工具回放，未在 Jetson 上测量。

## 选模

每 94 步跑完整验证集。四类任务各自计算计划准确率和严格成功率的均值，再对四类取平均。同分保留较早检查点。第 470 步和最后一步并列，使用第 470 步。验证集用于选模，测试集用于最终比较。

|步数|计划准确率|严格成功率|综合分|
|---:|---:|---:|---:|
|94|78%|70%|74%|
|188|89.5%|78%|83.75%|
|282|87.5%|74.5%|81%|
|376|88%|77%|82.5%|
|470|91.5%|81.5%|86.5%|
|564|90.5%|82.5%|86.5%|

[训练记录](logs/train_energy_summary.json)包含 564 步训练、六次验证和合并。GPU 总耗能 385,127 J（106.98 Wh），其中 train 阶段 263,442 J（73.18 Wh）。[微调前验证记录](val/logs/eval_summary.json)与最终测试分开保存。

## 复现

Frigg 的独立输出目录包含展开符号链接的 train_scripts、prompts、data/v6（复制为 v6）和 backbone。使用 Qwen/Qwen3-0.6B 版本 c1899de289a04d12100db370d81485cdf75e47ca，model.safetensors SHA256 为 f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b。torch 2.14.1+cu130，transformers 5.24.1，peft 0.22.0，trl 1.18.2。把 `platforms/workstation/lora_training/train_by_variant/train_standard_lora.sh` 复制至该目录的 `train_scripts/` 下，运行 `bash train_scripts/train_standard_lora.sh --small`。归档将 model/logs 和 test 合并至 logs。

在项目根目录重放测试输出并积分功耗记录，运行以下命令。

```sh
./n12 python analysis/frigg/audit.py results/n12-v7-06bmlHU0hrz --neither
./n12 python analysis/frigg/audit.py results/n12-v7-06bmlHU0hrz/val --neither --validation
```

## 测试集

Minimal 和 LoRA 使用同一短提示，Neither 使用删去并行和条件两行规则的提示。按[既有指标](../../docs/reports/MAIN_METRICS.md)汇总。推理秒数为每题参与的批量生成时间，未包含真实工具执行。J/成功包括所有失败任务耗电。单次试训未设置同尺寸普通 LoRA 对照，无法单独归因于加权，也未测分布外泛化。

|方法|Sample-F1|计划准确率|诊断 Macro-F1|严格成功率|推理秒/题|J/题|J/成功|
|---|---:|---:|---:|---:|---:|---:|---:|
|Minimal|65.35%|43.50%|15.11%|2.00% (8/400)|2.192|49.05|2452.33|
|Neither|70.51%|48.00%|26.08%|19.75% (79/400)|2.533|70.65|357.73|
|LoRA + Minimal|92.56%|86.75%|85.95%|77.00% (308/400)|1.999|49.21|63.91|

三组共 1,200 条测试输出通过逐轮重放，功耗积分与摘要一致。LoRA 的条件题严格通过 56/100，单工具 78/100，并行 74/100，无工具 100/100。按原规则评分，若额外拒绝把 mW 写成 MW 的摘要，Minimal 和 Neither 各少通过一题，LoRA 不变。
