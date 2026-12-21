# N12 · Jetson 部署结果

主测试每组 400 题，板端真实推理，工具返回冻结快照。能耗包含失败请求。最后一列来自另一组 200 道条件题，横线表示该配置未参加这组确认测试。

|模型|方法|权重|通过 /400|秒/题|J/题|J/成功|条件通过 /200|
|---|---|---|---:|---:|---:|---:|---:|
|0.6B|Base|4-bit|15|2.11|19.81|528.35|—|
|0.6B|Base|8-bit|13|2.01|21.42|659.12|—|
|0.6B|Prompt|4-bit|51|2.36|22.50|176.47|—|
|0.6B|Prompt|8-bit|69|1.95|20.93|121.34|—|
|0.6B|Standard LoRA|4-bit|297|1.88|17.64|23.76|—|
|0.6B|Standard LoRA|8-bit|310|1.77|18.86|24.34|—|
|0.6B|Branch LoRA|4-bit|294|2.01|18.82|25.60|121|
|0.6B|Branch LoRA|8-bit|332|1.75|18.63|22.45|149|
|0.6B|Balanced LoRA|4-bit|330|1.75|16.34|19.80|121|
|0.6B|Balanced LoRA|8-bit|367|1.60|16.97|18.50|142|
|1.7B|Base|4-bit|20|3.36|36.63|732.63|—|
|1.7B|Base|8-bit|51|4.01|47.08|369.27|—|
|1.7B|Prompt|4-bit|156|3.25|35.48|90.97|—|
|1.7B|Prompt|8-bit|162|4.25|49.81|122.98|—|
|1.7B|Standard LoRA|4-bit|324|3.33|36.39|44.92|—|
|1.7B|Standard LoRA|8-bit|341|3.85|45.27|53.10|—|
|1.7B|Branch LoRA|4-bit|352|3.22|35.20|40.00|127|
|1.7B|Branch LoRA|8-bit|357|3.71|43.73|48.99|165|
|1.7B|Balanced LoRA|4-bit|356|2.95|32.11|36.07|113|
|1.7B|Balanced LoRA|8-bit|375|3.39|39.88|42.54|158|
|4B|Base|4-bit|94|7.22|78.59|334.44|—|
|4B|Base|8-bit|116|7.74|93.27|321.61|—|
|4B|Prompt|4-bit|184|7.59|82.65|179.67|—|
|4B|Prompt|8-bit|181|8.09|97.12|214.62|—|
|4B|Standard LoRA|4-bit|361|7.29|79.18|87.74|110|
|4B|Standard LoRA|8-bit|369|7.94|95.32|103.33|122|
|4B|Branch LoRA|4-bit|379|7.06|76.78|81.04|162|
|4B|Branch LoRA|8-bit|385|7.78|93.39|97.03|165|
|4B|Balanced LoRA|4-bit|386|6.76|73.38|76.04|171|
|4B|Balanced LoRA|8-bit|383|7.40|88.77|92.71|171|

## 400 题主测试的精度覆盖

每一格列出有完整逐题记录的权重位宽。工作站记录、试跑和确认集不计入。

|尺寸|Base|Prompt|Standard LoRA|Branch LoRA|Balanced LoRA|
|---|---:|---:|---:|---:|---:|
|0.6B|4-bit / 8-bit|4-bit / 8-bit|4-bit / 8-bit|4-bit / 8-bit|4-bit / 8-bit|
|1.7B|4-bit / 8-bit|4-bit / 8-bit|4-bit / 8-bit|4-bit / 8-bit|4-bit / 8-bit|
|4B|4-bit / 8-bit|4-bit / 8-bit|4-bit / 8-bit|4-bit / 8-bit|4-bit / 8-bit|

[4-bit 主对照和回本估算](4bit.md) · [补测协议](../../docs/precision.md)

Base 是短指令，Prompt 增加规则和示例。Standard LoRA 加权学习关键字段，Branch LoRA 加入成对条件决策，Balanced LoRA 进一步均衡句式并规范摘要。

[论文](../../report/paper/N12_paper.pdf) · [回本计算](../../docs/n12-energy.html) · [完整总表](README.md) · [原始日志索引](precision.csv)

[按题型拆分](precision_tasks.csv) · [4-bit 与 8-bit 对照](8bit.md) · [条件确认](precision_condition.csv) · [现场故障](live.csv) · [缓存](cache.csv)

由 `./n12 report` 自动生成。工作站训练耗电和 Jetson 推理耗电的测量范围不同。
