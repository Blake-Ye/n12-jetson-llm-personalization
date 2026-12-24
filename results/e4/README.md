# Qwen3-1.7B · Balanced LoRA

[Results](../closure/README.md) · [Design](design.md) · [Manifest](freeze.json) · [Training](train_energy_summary.json) · [Metrics](metrics.json)

One RTX PRO 6000 run on Frigg selected checkpoint 376. GPU energy including validation: 122.92 Wh over 19.5 minutes.

Balanced (E4) kept the Branch (E3) hyperparameters, validation set, scorer and 1,600-example budget. It replaced 400 conditional cases and standardized 410 teacher summaries. These changes were evaluated together.

## Jetson · Conditional pairs

Task counts are out of 100.

|Model|Plan|Strict|Pairs|Stop|Continue|s/query|J/query|J/success|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|E3 Q4|132/200|127/200|42|85|42|3.21|34.93|55.01|
|E4 Q4|115/200|113/200|36|77|36|3.00|32.64|57.76|
|E3 Q8|170/200|165/200|72|86|79|3.99|47.03|57.01|
|E4 Q8|158/200|158/200|72|77|81|3.92|46.09|58.35|

- Q4 · Balanced − Branch (pair success): -6.00 pp, 95% CI [-15.00, +3.00].
- Q8 · Balanced − Branch (pair success): +0.00 pp, 95% CI [-7.00, +7.00].

|Model|Premature calls|Early stop|Extra|Final error after a correct plan|
|---|---:|---:|---:|---:|
|E3-Q4|12|40|1|5|
|E4-Q4|24|43|0|2|
|E3-Q8|8|5|7|5|
|E4-Q8|22|3|9|0|

Selected first errors. In `e4check-94-0`, GPU usage was 34.2%. Branch Q8 stopped after the first reading. Balanced Q8 requested temperature before seeing the GPU result.

## Jetson · Main test

Task counts are out of 100.

|Model|Plan|Strict|Single|Parallel|Conditional|s/query|J/query|J/success|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|E3 Q4|385/400|352/400|90|80|82|3.22|35.20|40.00|
|E4 Q4|371/400|356/400|97|87|72|2.95|32.11|36.07|
|E3 Q8|393/400|357/400|86|83|88|3.71|43.80|49.08|
|E4 Q8|389/400|375/400|97|89|89|3.39|39.91|42.57|

- Q4 · Balanced − Branch (case success): +1.00 pp, 95% CI [-3.86, +5.68].
- Q8 · Balanced − Branch (case success): +4.50 pp, 95% CI [-0.74, +9.75].

|Model|Sample-F1|Diagnosis macro-F1|Summary only|
|---|---:|---:|---:|
|E3-Q4|99.00%|92.39%|20|
|E4-Q4|98.35%|92.01%|2|
|E3-Q8|99.50%|93.63%|23|
|E4-Q8|99.75%|94.95%|2|

Bootstrap intervals use 10,000 draws of question pairs or scenario groups (seed 42). They exclude training and hardware variation. Confirmation varies wording and readings for known dependencies. Main-test Branch results use historical board logs. Energy integrates VDD_IN without idle subtraction.

## Frigg · Exploratory set

|Model|Validation /200|Conditional /200|Pairs /100|Parallel /100|
|---|---:|---:|---:|---:|
|E3 Q4|171|144|53|74|
|E3 Q8|175|169|77|83|
|E4 Q4|185|118|40|84|
|E4 Q8|188|170|79|94|

Check: `./n12 verify-report` · Regenerate: `./n12 python analysis/balanced_lora_report.py`
