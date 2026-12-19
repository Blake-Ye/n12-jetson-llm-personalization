# N12 v6 七项指标对照

同一批 400 道模拟题，Frigg RTX PRO 6000，批量 16。用 `./n12 metrics` 从日志生成本表。[实验设置](../../docs/reports/RESULTS.md) · [论文方法及评分限制](../../docs/reports/PAPER_RESULTS.md)

- 每题推理秒数取全部 400 题（含失败）的 `total_latency_ms` 均值并换算为秒。每题累加其参与的每轮批量生成及结果转列表时间，受同批最长输出影响。计时不含提示构造、分词、工具执行、排队和完整后处理。Jetson 单请求端到端任务时间待实测。
- Sample-F1 对每题去重后的工具名计算 F1 再平均，双方都为空记 1。计划准确率另查参数、重复、预算、依赖顺序和协议。不同调用协议对格式错误的处理有差异。诊断 Macro-F1 按状态类别平均。
- 严格成功使用 `e2e_strict_ok`，同时检查计划、原始 JSON、诊断、动作、证据和摘要。总评估 GPU 焦耳除以 400 或严格成功数，分子包括失败任务。零成功时单位成功能耗无定义。Zero 未要求诊断结构，对应项不作比较。
- 沿用原评分规则。若在无需工具题中额外接受 unsupported 和 refused，4B staged 从 155 升至 198 次成功，严格成功率排名会变化。该敏感性检查不改动主表。

## Qwen3-1.7B

|实验（点击查看逐题记录）|Sample-F1|计划准确率|诊断 Macro-F1|严格成功率|推理秒/题|J/题|J/成功任务|
|---|---:|---:|---:|---:|---:|---:|---:|
|[Baseline](../../results/n12-v6-5dt9VGV0/logs/eval_predictions_base.jsonl)|93.79%|73.75%|31.54%|21.25%|2.469|79.37|373.50|
|[Prompt v2](../../results/n12-v6-5dt9VGV0/logs/eval_predictions_prompt.jsonl)|91.35%|70.50%|51.58%|37.00%|3.611|146.75|396.63|
|[LoRA + Minimal](../../results/n12-v6-5dt9VGV0/logs/eval_predictions_lora.jsonl)|98.42%|91.25%|92.67%|80.75%|2.181|67.29|83.33|
|[Zero](../../results/n12-v6-zerolPK5l4uI/small/logs/eval_predictions_base.jsonl)|91.72%|73.75%|—|—|3.826|102.60|—|
|[LoRA + Zero](../../results/n12-v6-zerolPK5l4uI/small/logs/eval_predictions_lora.jsonl)|94.30%|88.00%|—|—|3.361|87.47|—|
|[staged](../../results/n12-v6-stageNPPpNaPI/small/logs/eval_predictions_staged.jsonl)|87.22%|69.75%|38.29%|15.25%|6.975|231.98|1521.16|
|[schema](../../results/n12-v6-paper7w0Gziax/small/logs/eval_predictions_schema.jsonl)|91.24%|70.75%|30.80%|28.25%|2.365|78.07|276.35|
|[examples](../../results/n12-v6-paper7w0Gziax/small/logs/eval_predictions_examples.jsonl)|92.09%|72.50%|31.16%|27.00%|2.537|84.20|311.85|
|[format_hint](../../results/n12-v6-paper7w0Gziax/small/logs/eval_predictions_format_hint.jsonl)|91.10%|71.25%|28.67%|13.00%|2.529|88.05|677.28|
|[tools_role](../../results/n12-v6-paper7w0Gziax/small/logs/eval_predictions_tools_role.jsonl)|93.55%|73.25%|38.57%|5.25%|2.421|81.24|1547.37|
|[pfc](../../results/n12-v6-paper7w0Gziax/text_small/logs/eval_predictions_pfc.jsonl)|90.77%|45.00%|22.07%|7.00%|2.801|102.18|1459.74|
|[pfc_role](../../results/n12-v6-paper7w0Gziax/text_small/logs/eval_predictions_pfc_role.jsonl)|93.05%|56.00%|40.60%|1.00%|2.697|93.73|9372.68|
|[decision](../../results/n12-v6-paper7w0Gziax/text_small/logs/eval_predictions_decision.jsonl)|41.47%|27.50%|25.10%|8.25%|2.363|87.02|1054.83|
|[decision_scope](../../results/n12-v6-paper7w0Gziax/text_small/logs/eval_predictions_decision_scope.jsonl)|30.95%|0.00%|0.00%|0.00%|2.270|53.69|—|
|[iffc](../../results/n12-v6-paper7w0Gziax/text_small/logs/eval_predictions_iffc.jsonl)|82.34%|26.00%|12.89%|0.50%|4.151|143.30|28660.40|
|[iffc_examples](../../results/n12-v6-paper7w0Gziax/text_small/logs/eval_predictions_iffc_examples.jsonl)|77.94%|26.25%|13.13%|1.25%|3.952|139.54|11163.55|

## Qwen3-4B

|实验（点击查看逐题记录）|Sample-F1|计划准确率|诊断 Macro-F1|严格成功率|推理秒/题|J/题|J/成功任务|
|---|---:|---:|---:|---:|---:|---:|---:|
|[Baseline](../../results/n12-v6-4b-8gFQKlVV/logs/eval_predictions_base.jsonl)|78.25%|66.75%|30.20%|27.25%|2.743|87.70|321.85|
|[Prompt v2](../../results/n12-v6-4b-8gFQKlVV/logs/eval_predictions_prompt.jsonl)|94.64%|71.75%|70.37%|46.50%|5.370|171.60|369.03|
|[Zero](../../results/n12-v6-zerolPK5l4uI/large/logs/eval_predictions_base.jsonl)|95.75%|76.00%|—|—|4.938|153.59|—|
|[staged](../../results/n12-v6-stageNPPpNaPI/large/logs/eval_predictions_staged.jsonl)|93.71%|69.25%|64.38%|38.75%|8.576|257.06|663.37|
|[schema](../../results/n12-v6-paper7w0Gziax/large/logs/eval_predictions_schema.jsonl)|89.04%|72.00%|32.13%|31.25%|3.613|114.01|364.84|
|[examples](../../results/n12-v6-paper7w0Gziax/large/logs/eval_predictions_examples.jsonl)|85.23%|70.75%|32.31%|38.50%|3.164|103.22|268.11|
|[format_hint](../../results/n12-v6-paper7w0Gziax/large/logs/eval_predictions_format_hint.jsonl)|82.76%|70.00%|31.84%|34.75%|3.066|101.60|292.36|
|[tools_role](../../results/n12-v6-paper7w0Gziax/large/logs/eval_predictions_tools_role.jsonl)|95.33%|75.75%|60.90%|41.25%|3.486|108.41|262.81|
|[pfc](../../results/n12-v6-paper7w0Gziax/text_large/logs/eval_predictions_pfc.jsonl)|94.58%|70.75%|34.92%|36.25%|3.069|99.08|273.33|
|[pfc_role](../../results/n12-v6-paper7w0Gziax/text_large/logs/eval_predictions_pfc_role.jsonl)|88.67%|69.00%|49.62%|34.00%|2.878|97.51|286.79|
|[decision](../../results/n12-v6-paper7w0Gziax/text_large/logs/eval_predictions_decision.jsonl)|88.96%|14.00%|9.76%|7.00%|3.823|122.90|1755.69|
|[decision_scope](../../results/n12-v6-paper7w0Gziax/text_large/logs/eval_predictions_decision_scope.jsonl)|25.00%|0.00%|0.00%|0.00%|2.578|64.70|—|
|[iffc](../../results/n12-v6-paper7w0Gziax/text_large/logs/eval_predictions_iffc.jsonl)|92.73%|32.50%|50.93%|20.25%|7.135|247.19|1220.70|
|[iffc_examples](../../results/n12-v6-paper7w0Gziax/text_large/logs/eval_predictions_iffc_examples.jsonl)|90.73%|33.75%|52.63%|21.75%|7.466|258.61|1188.99|
