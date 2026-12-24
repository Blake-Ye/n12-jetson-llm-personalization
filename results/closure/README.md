# N12 · Experimental results / 实验结果

[Q4 vs Q8 / 量化对照](8bit.md) · [30 configurations / 主测](precision.csv) · [14 confirmation runs / 条件确认](precision_condition.csv)

The original runs below include earlier Q8 measurements. The Q4/Q8 study above pairs the later Q8 runs separately.

下表保留早期 Q8 测量。上方量化对照使用后续 Q8 复测结果，两个批次分开统计。

[Q4 / 四位量化](4bit.md) · [Overview / 概览](overview.md) · [Tasks / 题型](by_task.csv) · [Matched traces / 匹配轨迹](matched_precision.csv)

[Metrics / 指标](metrics.csv) · [Paired intervals / 配对区间](paired.csv) · [Repeats / 逐轮复测](rounds.csv) · [Variation / 波动](spread.csv)

`./n12 verify-report` checks the archive. `./n12 report` regenerates the files.

`./n12 verify-report` 只读核验，`./n12 report` 重新生成文件。

## Run labels / 实验代号

Minimal = Base · Neither = Prompt · E0 = Standard LoRA · E3 = Branch LoRA · E4 = Balanced LoRA

## Coverage / 数据范围

|Data / 数据|Runs / 记录|Scope / 范围|
|---|---|---|
|[v6](metrics.csv)|Jetson 20, Frigg 9|400 cases each / 每组 400 题|
|[Pairs / 配对](paired.csv)|Jetson 190, Frigg 36|Within platform / 同平台比较|
|[Training / 训练](training.csv)|12 runs / 次|GPU energy includes validation. One run per configuration. / GPU 能耗包含验证，每种配置仅训练一次。|
|[conditional-v1](generalization.csv)|Frigg 16 × (200 + 100)|Conditional and parallel cases used for selection / 选模用条件题和并行题|
|[Subset / 条件子集](generalization.csv)|Frigg 1.7B, 4B E0 Q4 × 200|Reused questions / 沿用上述条件题|
|[closure](generalization.csv)|Jetson 3|First blind set / 首次盲测：1.7B E0 Q4, E3 Q4/Q8|
|[e4-confirmation](generalization.csv)|Jetson 12|Known dependencies across three sizes / 三个尺寸，已知工具依赖|
|[Errors / 错误](errors.csv) · [E3 Q8](failures.csv)|29 + 33|Main and generalization runs / 主测与泛化，前五类错误互斥|
|[Repeats / 复测](rounds.csv) · [Spread / 波动](spread.csv)|9 × 3 × 40|Fixed cases / 固定题目|
|[Live / 现场](live.csv)|176/180 valid / 有效|6 conditions / 六种条件|
|[Cache / 缓存](cache.csv) · [Thermals / 温度](thermal.csv)|4 cases × 3 modes × 3 runs|Additional runs / 追加实验|
|[Calibration / 校准](../../docs/reports/IMATRIX_06.md) · [External control / 外部对照](../flash-conditional/comparison.json) · [Prompt](../../docs/reports/PROMPT_RESEARCH.md)|Historical / 历史|Outside the main table / 未纳入主表|
|[Earlier cache study / 早期缓存实验](../../docs/reports/PROMPT_CACHE.md)|Agent 4, replay 8|Prompt v2, 3 modes × 3 runs / 三种模式各三轮|

## Live trials and caching / 现场试验与缓存

The original 1.7B Branch CPU control used lifetime mean load. [Later runs](../sizes-v1/design.md) required ≥80% in three consecutive one-second windows. An [interrupted run](../sizes-v1/live/interrupted-17-e4-q8.jsonl) of 18 trials is excluded.

原 1.7B Branch 的 CPU 对照使用进程生命周期平均值。后续实验要求连续三个 1 秒窗口均达到 80%。另一次中断的 18 条记录未计入。

|Model / 模型|Valid /30 有效|Hits / 命中|With summary / 摘要也通过|Valid CPU /5|s/trial 秒/次|Agent J/trial 焦耳/次|
|---|---:|---:|---:|---:|---:|---:|
|1.7B E3 Q8|27|27/27|22|2|3.91|39.83|
|1.7B E4 Q8|30|30/30|30|5|3.48|34.68|
|0.6B E3 Q8|30|30/30|25|5|2.14|17.83|
|0.6B E4 Q8|30|28/30|28|5|1.93|15.57|
|4B E0 Q4|29|25/29|25|5|7.03|71.06|
|4B E4 Q4|30|28/30|28|5|6.40|64.23|

Validity follows `fixture_ok`. A hit requires the requested probe to succeed and the status to match. Power includes the workload and board baseline. GPU control readings precede inference, which can change utilization.

有效性沿用 `fixture_ok`。命中要求指定探针成功且状态正确。整板功率包含负载和系统底耗。GPU 对照在推理前采集，推理本身可能影响读数。

Cache off → prefix reuse, 12 requests per mode. Event matching ignores random call IDs but checks calls, arguments, results and final text. Model hashes were not recorded per request.

关闭缓存 → 前缀复用，每种模式 12 题次。事件匹配核对工具、参数、结果和最终文本，忽略随机调用编号。没有逐题记录模型哈希。

|Model / 模型|s/query 秒/题|J/query 焦耳/题|Saving / 节能|Prefill / 预填|Matched /12 一致|Plan /12 计划正确|
|---|---:|---:|---:|---:|---:|---:|
|1.7B E4 Q8|4.77→3.10|53.36→35.98|32.6%|2242.2→180.5|12|12→12|
|0.6B E3 Q8|2.29→1.57|23.60→16.38|30.6%|2242.2→180.5|12|12→12|
|0.6B E4 Q8|2.00→1.38|20.71→14.37|30.6%|1942.8→159.8|12|9→9|
|4B E0 Q4|11.46→6.85|119.61→74.32|37.9%|2242.2→180.5|12|9→9|
|4B E4 Q4|10.59→5.98|110.00→64.60|41.3%|2242.2→180.5|12|12→12|

## Jetson · Conditional cases / 条件题

Each set contains 100 questions with two observations each: stop or continue. Both must pass for pair credit. [Paired intervals](conditional_paired.csv) use 10,000 draws of whole pairs within each set.

每个集合含 100 个问题，每题各有应停和应继续两种观测。两题均严格通过才算一对通过。[配对区间](conditional_paired.csv)在各集合内按整对重采样 10,000 次。

|Set / 集合|Model / 配置|Strict /200 通过|Pairs /100 成对|Stop /100 应停|Continue /100 应继续|s/query 秒/题|J/query 焦耳/题|J/success 焦耳/成功|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|closure|1.7B E0 Q4|87|19|62|25|3.36|36.82|84.64|
|closure|1.7B E3 Q4|142|55|85|57|3.22|35.03|49.34|
|closure|1.7B E3 Q8|169|77|86|83|3.96|46.55|55.09|
|e4-confirmation|1.7B E3 Q4|127|42|85|42|3.21|34.93|55.01|
|e4-confirmation|1.7B E3 Q8|165|72|86|79|3.99|47.03|57.01|
|e4-confirmation|1.7B E4 Q4|113|36|77|36|3.00|32.64|57.76|
|e4-confirmation|1.7B E4 Q8|158|72|77|81|3.92|46.09|58.35|
|e4-confirmation|0.6B E3 Q8|149|66|82|67|1.85|19.69|26.43|
|e4-confirmation|0.6B E4 Q8|142|57|81|61|1.77|18.79|26.46|
|e4-confirmation|4B E0 Q4|110|41|42|68|8.84|96.01|174.56|
|e4-confirmation|4B E3 Q4|162|71|71|91|8.13|88.00|108.64|
|e4-confirmation|4B E4 Q4|171|81|81|90|7.52|81.39|95.20|
|e4-confirmation|4B E4 Q8|171|83|86|85|8.07|96.66|113.05|
|e4-confirmation|0.6B E3 Q4|121|44|71|50|2.16|20.26|33.49|
|e4-confirmation|0.6B E4 Q4|121|47|70|51|1.97|18.46|30.52|

## Main test / 主测试

Each configuration ran 400 cases. Strict success requires both the plan and the final diagnosis. Energy per success includes failed requests.

每组 400 题。调用计划和最终诊断均通过才计为严格成功。每成功能耗为全部题目的总焦耳除以严格通过数。

### Jetson

15 W, whole-board VDD_IN, one request at a time. Includes tool replay; excludes warm-up and cooling. / 整板功耗，单请求，含工具回放，不含预热与冷却。

|Model / 模型|Pass / 通过|Strict / 成功率|Conditional / 条件|W|s/query 秒/题|J/query 焦耳/题|J/success 焦耳/成功|
|---|---:|---:|---:|---:|---:|---:|---:|
|[0.6B Minimal Q4](../../results/orin-weighted-v6/0.6B-base/summary.json)|15/400|3.75%|3.00%|9.37|2.114|19.81|528.35|
|[0.6B Neither Q4](../../results/orin-weighted-v6/0.6B-neither/summary.json)|51/400|12.75%|6.00%|9.53|2.360|22.50|176.47|
|[0.6B E0 Q4](../../results/orin-weighted-v6/0.6B-lora/summary.json)|297/400|74.25%|50.00%|9.36|1.884|17.64|23.76|
|[1.7B Minimal Q4](../../results/orin-weighted-v6/1.7B-base/summary.json)|20/400|5.00%|0.00%|10.91|3.358|36.63|732.63|
|[1.7B Neither Q4](../../results/orin-weighted-v6/1.7B-neither/summary.json)|156/400|39.00%|5.00%|10.92|3.248|35.48|90.97|
|[1.7B E0 Q4](../../results/orin-weighted-v6/1.7B-lora/summary.json)|324/400|81.00%|54.00%|10.91|3.335|36.39|44.92|
|[4B Minimal Q4](../../results/orin-weighted-v6/4B-base/summary.json)|94/400|23.50%|11.00%|10.89|7.218|78.59|334.44|
|[4B Neither Q4](../../results/orin-weighted-v6/4B-neither/summary.json)|184/400|46.00%|4.00%|10.89|7.588|82.65|179.67|
|[4B E0 Q4](../../results/orin-weighted-v6/4B-lora/summary.json)|361/400|90.25%|78.00%|10.86|7.290|79.18|87.74|
|[0.6B E3 Q8](../../results/follow-80G4wjLA/orin/06-lora-q8/summary.json)|332/400|83.00%|70.00%|10.64|1.754|18.66|22.48|
|[1.7B E3 Q4](../../results/follow-80G4wjLA/orin/17-lora-q4/summary.json)|352/400|88.00%|82.00%|10.95|3.216|35.20|40.00|
|[1.7B E3 Q8](../../results/follow-80G4wjLA/orin/17-lora-q8/summary.json)|357/400|89.25%|88.00%|11.79|3.714|43.80|49.08|
|[1.7B E4 Q4](../../results/e4/17-e4-q4/summary.json)|356/400|89.00%|72.00%|10.88|2.950|32.11|36.07|
|[1.7B E4 Q8](../../results/e4/17-e4-q8/summary.json)|375/400|93.75%|89.00%|11.76|3.392|39.91|42.57|
|[0.6B E4 Q8](../../results/sizes-v1/test/06-e4-q8/summary.json)|367/400|91.75%|83.00%|10.61|1.600|16.98|18.50|
|[4B E3 Q4](../../results/sizes-v1/test/4b-e3-q4/summary.json)|379/400|94.75%|95.00%|10.87|7.065|76.78|81.04|
|[4B E4 Q4](../../results/sizes-v1/test/4b-e4-q4/summary.json)|386/400|96.50%|97.00%|10.86|6.758|73.38|76.04|
|[4B E4 Q8](../../results/sizes-v1/test/4b-e4-q8/summary.json)|383/400|95.75%|95.00%|12.00|7.404|88.83|92.77|
|[0.6B E3 Q4](../../results/sizes-v1/test/06-e3-q4/summary.json)|294/400|73.50%|41.00%|9.38|2.005|18.82|25.60|
|[0.6B E4 Q4](../../results/sizes-v1/test/06-e4-q4/summary.json)|330/400|82.50%|65.00%|9.36|1.745|16.34|19.80|

### Frigg

GPU only, batch size 16. Time covers the batches processing each case. / 仅统计 GPU，批量 16，时间为每题参与的批量生成时长。

|Model / 模型|Pass / 通过|Strict / 成功率|Conditional / 条件|W|s/query 秒/题|J/query 焦耳/题|J/success 焦耳/成功|
|---|---:|---:|---:|---:|---:|---:|---:|
|[0.6B Minimal BF16](../../results/n12-v7-06bmlHU0hrz/logs/eval_summary.json)|8/400|2.00%|0.00%|271.30|2.192|49.05|2452.33|
|[0.6B Neither BF16](../../results/n12-v7-06bmlHU0hrz/logs/eval_summary.json)|79/400|19.75%|15.00%|358.55|2.533|70.65|357.73|
|[0.6B E0 BF16](../../results/n12-v7-06bmlHU0hrz/logs/eval_summary.json)|308/400|77.00%|56.00%|266.18|1.999|49.21|63.91|
|[1.7B Minimal BF16](../../results/n12-weighted-17b8nkWam7F/logs/eval_summary.json)|85/400|21.25%|3.00%|325.03|2.479|79.30|373.20|
|[1.7B Neither BF16](../../results/n12-weighted-17b8nkWam7F/logs/eval_summary.json)|163/400|40.75%|2.00%|376.04|3.194|125.21|307.26|
|[1.7B E0 BF16](../../results/n12-weighted-17b8nkWam7F/logs/eval_summary.json)|344/400|86.00%|73.00%|332.67|2.249|69.61|80.94|
|[4B Minimal BF16](../../results/n12-weighted-4bB6mqWuig/logs/eval_summary.json)|109/400|27.25%|5.00%|395.96|2.812|93.23|342.12|
|[4B Neither BF16](../../results/n12-weighted-4bB6mqWuig/logs/eval_summary.json)|180/400|45.00%|2.00%|441.54|5.010|162.97|362.15|
|[4B E0 BF16](../../results/n12-weighted-4bB6mqWuig/logs/eval_summary.json)|371/400|92.75%|89.00%|403.06|3.458|122.27|131.83|

## Jetson · Paired differences / 配对差值

Left minus right, with 95% percentile intervals from 10,000 paired bootstrap draws over 52 scenario groups (seed 42). Ratios are recomputed per draw; zero denominators are excluded. Intervals cover case mix only, without multiplicity correction.

左减右。以 52 个场景组为单位配对重采样 10,000 次，种子 42，取 95% 百分位区间。每次重新计算比值，剔除零分母。区间只反映场景组成变化，未校正多重比较。

|Left vs right / 左与右|Wins / losses 新增与丢失|Δ strict (pp) / 成功率差|Δ s/query 秒/题|Δ J/query 焦耳/题|Δ J/success 焦耳/成功|
|---|---:|---:|---:|---:|---:|
|0.6B E3 Q8 vs 0.6B E0 Q4|55 / 20|+8.75 [+2.37, +15.74]|-0.13 [-0.19, -0.06]|+1.01 [+0.45, +1.75]|-1.28 [-4.21, +0.56]|
|0.6B E3 Q4 vs 0.6B E0 Q4|50 / 53|-0.75 [-9.85, +7.55]|+0.12 [+0.05, +0.20]|+1.18 [+0.46, +1.97]|+1.84 [-1.23, +6.31]|
|0.6B E4 Q4 vs 0.6B E0 Q4|56 / 23|+8.25 [+2.59, +14.66]|-0.14 [-0.21, -0.07]|-1.31 [-2.02, -0.62]|-3.96 [-7.38, -2.11]|
|1.7B E3 Q4 vs 1.7B E0 Q4|47 / 19|+7.00 [+0.28, +14.60]|-0.12 [-0.21, -0.04]|-1.19 [-2.26, -0.30]|-4.92 [-11.48, -0.96]|
|1.7B E3 Q4 vs 4B E0 Q4|23 / 32|-2.25 [-7.49, +3.37]|-4.07 [-4.83, -3.46]|-43.98 [-52.07, -37.34]|-47.74 [-60.33, -38.55]|
|1.7B E3 Q8 vs 4B E0 Q4|25 / 29|-1.00 [-6.91, +5.41]|-3.58 [-4.26, -3.01]|-35.38 [-42.23, -29.68]|-38.66 [-50.63, -30.33]|
|1.7B E4 Q8 vs 4B E0 Q4|26 / 12|+3.50 [-2.09, +9.91]|-3.90 [-4.62, -3.29]|-39.27 [-46.61, -33.03]|-45.17 [-58.02, -35.66]|
|4B E3 Q4 vs 4B E0 Q4|25 / 7|+4.50 [-0.27, +10.53]|-0.23 [-0.37, -0.10]|-2.40 [-3.93, -1.03]|-6.70 [-14.92, -1.25]|
|0.6B E4 Q8 vs 0.6B E3 Q8|48 / 13|+8.75 [+2.94, +15.95]|-0.15 [-0.23, -0.09]|-1.68 [-2.48, -0.97]|-3.98 [-7.08, -2.03]|
|1.7B E3 Q8 vs 1.7B E3 Q4|24 / 19|+1.25 [-1.69, +4.29]|+0.50 [+0.41, +0.61]|+8.60 [+7.32, +10.20]|+9.08 [+7.09, +11.78]|
|1.7B E4 Q4 vs 1.7B E3 Q4|25 / 21|+1.00 [-3.86, +5.68]|-0.27 [-0.39, -0.15]|-3.09 [-4.47, -1.81]|-3.93 [-7.04, -1.43]|
|1.7B E4 Q8 vs 1.7B E3 Q8|28 / 10|+4.50 [-0.74, +9.75]|-0.32 [-0.47, -0.18]|-3.90 [-5.70, -2.22]|-6.51 [-11.16, -2.96]|
|1.7B E4 Q8 vs 1.7B E4 Q4|25 / 6|+4.75 [+1.16, +8.78]|+0.44 [+0.34, +0.59]|+7.80 [+6.35, +9.81]|+6.49 [+5.09, +8.02]|
|1.7B E4 Q4 vs 4B E4 Q4|5 / 35|-7.50 [-13.15, -2.63]|-3.81 [-4.53, -3.26]|-41.27 [-49.02, -35.30]|-39.96 [-47.19, -34.36]|
|1.7B E4 Q8 vs 0.6B E4 Q8|25 / 17|+2.00 [-3.06, +6.80]|+1.79 [+1.56, +2.09]|+22.93 [+20.05, +26.69]|+24.07 [+20.58, +29.08]|
|1.7B E4 Q8 vs 4B E4 Q8|5 / 13|-2.00 [-6.29, +1.33]|-4.01 [-4.70, -3.47]|-48.92 [-57.28, -42.37]|-50.20 [-59.84, -42.92]|
|4B E4 Q4 vs 4B E3 Q4|9 / 2|+1.75 [+0.46, +3.36]|-0.31 [-0.49, -0.15]|-3.41 [-5.48, -1.67]|-5.00 [-8.23, -2.59]|
|4B E4 Q8 vs 4B E4 Q4|1 / 4|-0.75 [-2.16, +0.39]|+0.65 [+0.56, +0.75]|+15.45 [+13.57, +17.88]|+16.74 [+14.27, +20.15]|
|0.6B E4 Q4 vs 0.6B E3 Q4|68 / 32|+9.00 [+0.72, +19.07]|-0.26 [-0.36, -0.17]|-2.48 [-3.44, -1.63]|-5.80 [-11.48, -2.67]|

The CSV lists all within-platform pairs and valid draw counts. Frigg has only run-level GPU energy measurements.

CSV 包含所有同平台配对和有效抽样次数。Frigg 仅提供整轮 GPU 能耗。

## Jetson · Repeated runs / 重复测量

Three warm runs used the same 40 cases in the same order, ten per task type. Values are mean ± sample SD [min, max]. Power is total energy divided by request time.

每类固定抽取 10 题，共 40 题，按相同顺序运行三轮，每轮预热。表中为均值 ± 轮间样本标准差 [最小值, 最大值]，功率为总焦耳除以请求总时长。

|Model / 模型|W|s/query 秒/题|J/query 焦耳/题|J/success 焦耳/成功|
|---|---:|---:|---:|---:|
|1.7B E0 Q4|10.955 ± 0.007 [10.949, 10.963]|3.293 ± 0.003 [3.290, 3.295]|36.079 ± 0.007 [36.073, 36.086]|42.446 ± 0.008 [42.439, 42.454]|
|1.7B E3 Q4|10.912 ± 0.003 [10.909, 10.915]|3.238 ± 0.001 [3.237, 3.240]|35.337 ± 0.009 [35.328, 35.345]|42.833 ± 0.010 [42.822, 42.842]|
|1.7B E3 Q8|11.787 ± 0.001 [11.786, 11.787]|3.759 ± 0.001 [3.758, 3.760]|44.310 ± 0.010 [44.298, 44.319]|50.640 ± 0.012 [50.627, 50.650]|
|1.7B E4 Q4|10.884 ± 0.016 [10.867, 10.898]|2.994 ± 0.009 [2.988, 3.004]|32.581 ± 0.058 [32.534, 32.646]|37.236 ± 0.066 [37.181, 37.309]|
|1.7B E4 Q8|11.754 ± 0.019 [11.732, 11.767]|3.444 ± 0.001 [3.443, 3.445]|40.480 ± 0.051 [40.421, 40.510]|41.518 ± 0.053 [41.457, 41.549]|
|0.6B E3 Q8|10.647 ± 0.005 [10.641, 10.651]|1.804 ± 0.000 [1.804, 1.805]|19.212 ± 0.006 [19.205, 19.217]|25.616 ± 0.009 [25.607, 25.623]|
|0.6B E4 Q8|10.616 ± 0.002 [10.615, 10.618]|1.648 ± 0.001 [1.647, 1.649]|17.497 ± 0.009 [17.487, 17.505]|17.946 ± 0.009 [17.936, 17.954]|
|4B E0 Q4|10.872 ± 0.008 [10.864, 10.880]|7.277 ± 0.005 [7.272, 7.282]|79.121 ± 0.010 [79.110, 79.131]|85.536 ± 0.011 [85.525, 85.547]|
|4B E4 Q4|10.852 ± 0.004 [10.847, 10.854]|6.844 ± 0.003 [6.840, 6.846]|74.265 ± 0.027 [74.239, 74.293]|76.169 ± 0.028 [76.142, 76.198]|

These repeats measure short-term variation on the subset. / 复测只反映固定子集的短期波动。

## Related records / 相关记录

[Live trials / 现场](supplement.md) · [Training / 训练](../../docs/reports/WEIGHTED_LORA.md) · [Jetson Q4](../../docs/reports/ORIN_WEIGHTED.md) · [Branch LoRA](../../docs/reports/E3_RESULTS.md) · [Cache / 缓存](../../docs/reports/PROMPT_CACHE.md) · [Prompt](../../docs/reports/MAIN_METRICS.md)

[Balanced LoRA](../e4/README.md) · [Design / 设计](../e4/design.md)
