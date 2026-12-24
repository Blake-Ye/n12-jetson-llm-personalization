# N12 · Experimental results

[Q4 vs Q8](8bit.md) · [30 configurations](precision.csv) · [14 confirmation runs](precision_condition.csv)

The original runs below include earlier Q8 measurements. The Q4/Q8 study above pairs the later Q8 runs separately.

[Q4](4bit.md) · [Overview](overview.md) · [Tasks](by_task.csv) · [Matched traces](matched_precision.csv)

[Metrics](metrics.csv) · [Paired intervals](paired.csv) · [Repeats](rounds.csv) · [Variation](spread.csv)

`./n12 verify-report` checks the archive. `./n12 report` regenerates the files.

## Run labels

Minimal = Base · Neither = Prompt · E0 = Standard LoRA · E3 = Branch LoRA · E4 = Balanced LoRA

## Coverage

|Data|Runs|Scope|
|---|---|---|
|[v6](metrics.csv)|Jetson 20, Frigg 9|400 cases each|
|[Pairs](paired.csv)|Jetson 190, Frigg 36|Within platform|
|[Training](training.csv)|12 runs|GPU energy includes validation. One run per configuration.|
|[conditional-v1](generalization.csv)|Frigg 16 × (200 + 100)|Conditional and parallel cases used for selection|
|[Subset](generalization.csv)|Frigg 1.7B, 4B E0 Q4 × 200|Reused questions|
|[closure](generalization.csv)|Jetson 3|First blind set: 1.7B E0 Q4, E3 Q4/Q8|
|[e4-confirmation](generalization.csv)|Jetson 12|Known dependencies across three sizes|
|[Errors](errors.csv) · [E3 Q8](failures.csv)|29 + 33|Main and generalization runs; the first five error categories are mutually exclusive|
|[Repeats](rounds.csv) · [Spread](spread.csv)|9 × 3 × 40|Fixed cases|
|[Live](live.csv)|176/180 valid|6 conditions|
|[Cache](cache.csv) · [Thermals](thermal.csv)|4 cases × 3 modes × 3 runs|Additional runs|
|[Calibration](../../docs/reports/IMATRIX_06.md) · [External control](../flash-conditional/comparison.json) · [Prompt](../../docs/reports/PROMPT_RESEARCH.md)|Historical|Outside the main table|
|[Earlier cache study](../../docs/reports/PROMPT_CACHE.md)|Agent 4, replay 8|Prompt v2, 3 modes × 3 runs|

## Live trials and caching

The original 1.7B Branch CPU control used lifetime mean load. [Later runs](../sizes-v1/design.md) required ≥80% in three consecutive one-second windows. An [interrupted run](../sizes-v1/live/interrupted-17-e4-q8.jsonl) of 18 trials is excluded.

|Model|Valid /30|Hits|With summary|Valid CPU /5|s/trial|Agent J/trial|
|---|---:|---:|---:|---:|---:|---:|
|1.7B E3 Q8|27|27/27|22|2|3.91|39.83|
|1.7B E4 Q8|30|30/30|30|5|3.48|34.68|
|0.6B E3 Q8|30|30/30|25|5|2.14|17.83|
|0.6B E4 Q8|30|28/30|28|5|1.93|15.57|
|4B E0 Q4|29|25/29|25|5|7.03|71.06|
|4B E4 Q4|30|28/30|28|5|6.40|64.23|

Validity follows `fixture_ok`. A hit requires the requested probe to succeed and the status to match. Power includes the workload and board baseline. GPU control readings precede inference, which can change utilization.

Cache off → prefix reuse, 12 requests per mode. Event matching ignores random call IDs but checks calls, arguments, results and final text. Model hashes were not recorded per request.

|Model|s/query|J/query|Saving|Prefill|Matched /12|Plan /12|
|---|---:|---:|---:|---:|---:|---:|
|1.7B E4 Q8|4.77→3.10|53.36→35.98|32.6%|2242.2→180.5|12|12→12|
|0.6B E3 Q8|2.29→1.57|23.60→16.38|30.6%|2242.2→180.5|12|12→12|
|0.6B E4 Q8|2.00→1.38|20.71→14.37|30.6%|1942.8→159.8|12|9→9|
|4B E0 Q4|11.46→6.85|119.61→74.32|37.9%|2242.2→180.5|12|9→9|
|4B E4 Q4|10.59→5.98|110.00→64.60|41.3%|2242.2→180.5|12|12→12|

## Jetson · Conditional cases

Each set contains 100 questions with two observations each: stop or continue. Both must pass for pair credit. [Paired intervals](conditional_paired.csv) use 10,000 draws of whole pairs within each set.

|Set|Model|Strict /200|Pairs /100|Stop /100|Continue /100|s/query|J/query|J/success|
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

## Main test

Each configuration ran 400 cases. Strict success requires both the plan and the final diagnosis. Energy per success includes failed requests.

### Jetson

15 W, whole-board VDD_IN, one request at a time. Includes tool replay; excludes warm-up and cooling.

|Model|Pass|Strict|Conditional|W|s/query|J/query|J/success|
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

GPU only, batch size 16. Time covers the batches processing each case.

|Model|Pass|Strict|Conditional|W|s/query|J/query|J/success|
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

## Jetson · Paired differences

Left minus right, with 95% percentile intervals from 10,000 paired bootstrap draws over 52 scenario groups (seed 42). Ratios are recomputed per draw; zero denominators are excluded. Intervals cover case mix only, without multiplicity correction.

|Left vs right|Wins / losses|Δ strict (pp)|Δ s/query|Δ J/query|Δ J/success|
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

## Jetson · Repeated runs

Three warm runs used the same 40 cases in the same order, ten per task type. Values are mean ± sample SD [min, max]. Power is total energy divided by request time.

|Model|W|s/query|J/query|J/success|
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

These repeats measure short-term variation on the subset.

## Related records

[Live trials](supplement.md) · [Training](../../docs/reports/WEIGHTED_LORA.md) · [Jetson Q4](../../docs/reports/ORIN_WEIGHTED.md) · [Branch LoRA](../../docs/reports/E3_RESULTS.md) · [Cache](../../docs/reports/PROMPT_CACHE.md) · [Prompt](../../docs/reports/MAIN_METRICS.md)

[Balanced LoRA](../e4/README.md) · [Design](../e4/design.md)
