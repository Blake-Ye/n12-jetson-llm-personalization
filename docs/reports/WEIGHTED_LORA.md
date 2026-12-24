# Qwen3 加权 LoRA 对比

Frigg RTX PRO 6000 Blackwell，BF16，v6 固定测试集 400 题，每类 100 题。Minimal 和 LoRA 使用相同短提示，Neither 使用统一长提示。按[原评分规则](MAIN_METRICS.md)重放所有输出并复核功耗。括号内为严格通过题数，条件计划准确率只统计条件题。

|规模|方法|Sample-F1|计划准确率|条件计划|诊断 Macro-F1|严格成功率|推理秒/题|J/题|J/成功|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|0.6B|[Minimal](../../results/n12-v7-06bmlHU0hrz/logs/eval_predictions_base.jsonl)|65.35%|43.50%|14.00%|15.11%|2.00% (8)|2.192|49.05|2452.33|
|0.6B|[Neither](../../results/n12-v7-06bmlHU0hrz/logs/eval_predictions_prompt.jsonl)|70.51%|48.00%|22.00%|26.08%|19.75% (79)|2.533|70.65|357.73|
|0.6B|[LoRA + Minimal](../../results/n12-v7-06bmlHU0hrz/logs/eval_predictions_lora.jsonl)|92.56%|86.75%|58.00%|85.95%|77.00% (308)|1.999|49.21|63.91|
|1.7B|[Minimal](../../results/n12-weighted-17b8nkWam7F/logs/eval_predictions_base.jsonl)|93.79%|73.75%|16.00%|31.54%|21.25% (85)|2.479|79.30|373.20|
|1.7B|[Neither](../../results/n12-weighted-17b8nkWam7F/logs/eval_predictions_prompt.jsonl)|91.85%|71.50%|18.00%|55.96%|40.75% (163)|3.194|125.21|307.26|
|1.7B|[LoRA + Minimal](../../results/n12-weighted-17b8nkWam7F/logs/eval_predictions_lora.jsonl)|98.88%|94.00%|78.00%|95.12%|86.00% (344)|2.249|69.61|80.94|
|4B|[Minimal](../../results/n12-weighted-4bB6mqWuig/logs/eval_predictions_base.jsonl)|78.25%|66.75%|6.00%|30.20%|27.25% (109)|2.812|93.23|342.12|
|4B|[Neither](../../results/n12-weighted-4bB6mqWuig/logs/eval_predictions_prompt.jsonl)|93.08%|70.75%|4.00%|73.84%|45.00% (180)|5.010|162.97|362.15|
|4B|[LoRA + Minimal](../../results/n12-weighted-4bB6mqWuig/logs/eval_predictions_lora.jsonl)|99.67%|98.00%|92.00%|94.70%|92.75% (371)|3.458|122.27|131.83|

## 加权 LoRA 在哪些题上有提升

各列均为 100 题中严格通过的题数。条件题要求模型根据工具返回值决定下一步，计划正确后还要通过最终答案评分。

|规模|无需工具|单工具|并行调用|条件调用|
|---|---:|---:|---:|---:|
|0.6B|100|78|74|56|
|1.7B|100|88|83|73|
|4B|100|91|91|89|

按同一题的 case_id 配对，统计更换模型后严格评分发生变化的题数。

|模型变化|失败转成功|成功转失败|净增加|
|---|---:|---:|---:|
|0.6B → 1.7B|51|15|+36|
|1.7B → 4B|40|13|+27|

## 训练与选模

训练集 1,600 段对话展开为 3,000 个助手回合，每次更新的有效批量为 16，训练 3 个 epoch，每 94 步在 200 题验证集评估。按四类任务的计划准确率和严格成功率均值选模，并列取最早一步。总电量含 6 次验证、加载和合并，仅统计 GPU。

|规模|微批量 × 累积次数|选中步数|验证严格成功率|总分钟|GPU Wh|
|---|---:|---:|---:|---:|---:|
|[0.6B](../../results/n12-v7-06bmlHU0hrz/logs/train_energy_summary.json)|8 × 2|470|81.50%|18.1|106.98|
|[1.7B](../../results/n12-weighted-17b8nkWam7F/logs/train_energy_summary.json)|2 × 8|376|87.50%|20.3|125.49|
|[4B](../../results/n12-weighted-4bB6mqWuig/logs/train_energy_summary.json)|2 × 8|188|91.00%|39.5|269.43|

各规模均使用 rank 16、alpha 32、学习率 0.00015 和相同加权规则。各尺寸共用 [train_standard_lora.sh](../../platforms/workstation/lora_training/train_by_variant/train_standard_lora.sh)，0.6B 追加 `--small`。推理批量均为 16，每题时间只统计参与的批量生成，不能代替 Jetson 单请求端到端实测。单次运行无法分离加权本身的因果贡献，也未检验分布外泛化。

在项目根目录运行 `./n12 python analysis/frigg/weighted_metrics.py` 可重新生成本表。
