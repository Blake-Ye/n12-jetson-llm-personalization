# Qwen3-1.7B · Balanced LoRA / 均衡训练结果

[Results / 总表](../closure/README.md) · [Design / 设计](design.md) · [Manifest / 清单](freeze.json) · [Training / 训练](train_energy_summary.json) · [Metrics / 指标](metrics.json)

One RTX PRO 6000 run on Frigg selected checkpoint 376. GPU energy including validation: 122.92 Wh over 19.5 minutes.

Frigg 上单次训练选中第 376 步。计入验证的 GPU 总能耗为 122.92 Wh，时长 19.5 分钟。

Balanced (E4) kept the Branch (E3) hyperparameters, validation set, scorer and 1,600-example budget. It replaced 400 conditional cases and standardized 410 teacher summaries. These changes were evaluated together.

Balanced（E4）沿用 Branch（E3）的超参数、验证集、评分器和 1,600 条训练规模。替换 400 条条件题，统一 410 条教师摘要，两项调整合并评估。

## Jetson · Conditional pairs / 条件确认集

Task counts are out of 100. / 各分项满分为 100。

|Model 配置|Plan 计划|Strict 通过|Pairs 成对|Stop 应停|Continue 应继续|s/query 秒/题|J/query 焦耳/题|J/success 焦耳/成功|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|E3 Q4|132/200|127/200|42|85|42|3.21|34.93|55.01|
|E4 Q4|115/200|113/200|36|77|36|3.00|32.64|57.76|
|E3 Q8|170/200|165/200|72|86|79|3.99|47.03|57.01|
|E4 Q8|158/200|158/200|72|77|81|3.92|46.09|58.35|

- Q4 · Balanced − Branch (pair success / 成对成功率): -6.00 pp, 95% CI [-15.00, +3.00].
- Q8 · Balanced − Branch (pair success / 成对成功率): +0.00 pp, 95% CI [-7.00, +7.00].

|Model 配置|Premature calls 首轮提前调用|Early stop 提前停止|Extra 多查|Final error 计划正确但最终失败|
|---|---:|---:|---:|---:|
|E3-Q4|12|40|1|5|
|E4-Q4|24|43|0|2|
|E3-Q8|8|5|7|5|
|E4-Q8|22|3|9|0|

Selected first errors. In `e4check-94-0`, GPU usage was 34.2%. Branch Q8 stopped after the first reading. Balanced Q8 requested temperature before seeing the GPU result.

上表只列部分首错类型。`e4check-94-0` 的 GPU 利用率为 34.2%。Branch Q8 读取后停止，Balanced Q8 在看到 GPU 结果前就请求了温度。

## Jetson · Main test / 主测试集

Task counts are out of 100. / 各分项满分为 100。

|Model 配置|Plan 计划|Strict 通过|Single 单工具|Parallel 并行|Conditional 条件|s/query 秒/题|J/query 焦耳/题|J/success 焦耳/成功|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|E3 Q4|385/400|352/400|90|80|82|3.22|35.20|40.00|
|E4 Q4|371/400|356/400|97|87|72|2.95|32.11|36.07|
|E3 Q8|393/400|357/400|86|83|88|3.71|43.80|49.08|
|E4 Q8|389/400|375/400|97|89|89|3.39|39.91|42.57|

- Q4 · Balanced − Branch (case success / 逐题成功率): +1.00 pp, 95% CI [-3.86, +5.68].
- Q8 · Balanced − Branch (case success / 逐题成功率): +4.50 pp, 95% CI [-0.74, +9.75].

|Model 配置|Sample-F1|Diagnosis 诊断 Macro-F1|Summary only 仅摘要失败|
|---|---:|---:|---:|
|E3-Q4|99.00%|92.39%|20|
|E4-Q4|98.35%|92.01%|2|
|E3-Q8|99.50%|93.63%|23|
|E4-Q8|99.75%|94.95%|2|

Bootstrap intervals use 10,000 draws of question pairs or scenario groups (seed 42). They exclude training and hardware variation. Confirmation varies wording and readings for known dependencies. Main-test Branch results use historical board logs. Energy integrates VDD_IN without idle subtraction.

按请求对或原场景组重采样 10,000 次，种子 42。区间不涵盖训练和硬件波动。确认集沿用已知依赖，改变措辞和观测。Branch 主测使用历史板端记录。整板能耗对 VDD_IN 积分，不扣空闲功耗。

## Frigg · Exploratory set / 历史探索集

|Model 配置|Validation 验证 /200|Conditional 条件 /200|Pairs 成对 /100|Parallel 并行 /100|
|---|---:|---:|---:|---:|
|E3 Q4|171|144|53|74|
|E3 Q8|175|169|77|83|
|E4 Q4|185|118|40|84|
|E4 Q8|188|170|79|94|

Check / 核验：`./n12 verify-report` · Regenerate / 重新生成：`./n12 python analysis/balanced_lora_report.py`
