# Qwen3 小模型工具调用的提示敏感性

## 可直接引用的证据

- [Chen、Chen 与 Kong，Attributing Structured-Output Gains in Function Calling，EMNLP Findings 2026，表 4–5](https://aclanthology.org/2026.findings-emnlp.764/)。BFCL 子集上，前置从成功轨迹提炼的 skill@235B，相对无技能提示，标准评分 Qwen3-1.7B 提高 17.7 个百分点，4B 降低 16.7 个百分点。对相同输出规范化重评后分别为 +17.7、−11.0。换用平衡示例池和不同提炼模型后，1.7B 增益缩至 +3.3。两个因素同时改变，无法单独归因。不能将该子集分数当作官方榜单成绩。
- [Sun 等，LLM Agents Already Know When to Call Tools，表 7](https://arxiv.org/pdf/2605.09252)。WHEN2TOOL 上，相对默认提示，强调工具昂贵、谨慎使用的 Sparse 提示使 Qwen3-1.7B 每题平均少调用 0.49 次，准确率下降 18.0 个百分点。论文标记为 4B-Instruct 的模型分别为 −0.73 次、−18.5 个百分点。任务有不同工具需求，不能用其降幅预测 Jetson 诊断结果。
- [Taheri 等，Small Reasoning Models are Instruction Followers in Function Calling，表 2](https://arxiv.org/pdf/2608.22472)。BFCL V3 Live 平均准确率从原生调用换到 IFFC，1.7B Think 从 74.6% 到 72.8%，4B Think 从 81.5% 到 86.7%。Non-Live 则分别为 83.0% 到 84.0%、88.6% 到 94.1%。涉及协议变化，两款均开启思考，N12 关闭思考。
- [Ok 与 Lee，Lost in the Prompt Order，ACL Findings 2026，表 4](https://aclanthology.org/2026.findings-acl.1921/)。阅读理解上，先放上下文再放问题和选项，相比先放问题和选项，Qwen3-1.7B 和 4B 平均高 17.1 和 18.1 个百分点。仅作为顺序敏感性的间接证据，不能解释特定工具示例的顺序效应。

## 与 N12 的对应关系

[400 题测试](MAIN_METRICS.md)中，v2 相对 Zero 的完整工具计划准确率分别下降 3.25、4.25 个百分点。Zero 保留原生工具模板，不承担结构化诊断要求。相对同样要求结构化诊断的 Minimal，v2 计划准确率分别变化 −3.25、+5.00 个百分点，严格成功率提高 15.75、19.25 个百分点，单位成功 GPU 能耗均上升。

[200 题验证消融](../../results/n12-v6-ablcJ4g5R3I/validation.md)中，反转三个示例后，1.7B 严格成功由 63 降至 34，需工具题 26→28，无工具题 37→6。4B 总数 100→109，需工具题 66→59，无工具题 34→50。按总分挑示例顺序会掩盖工具题上的相反变化。条件题只覆盖六个场景组，这些探索性结果不宜推广为普遍规律。

[现有提示](../../references/llm-tool-use-ft/prompts/prompt.md)把两项以上同轮并行与条件问题先查前置项并列，缺少明确的适用边界；仅输出 JSON 的要求未限定最终答复。建议固定工具定义、诊断阈值与评分，做 2×2 对照，分别只改并行适用范围和最终 JSON 的适用轮次。先按验证集完整计划及需工具严格成功筛选，单列无工具表现、超预算和能耗。已反复分析过旧测试集，最终泛化结论需用未参与调优的新场景确认。
