# N12 提示消融 · 验证集

[完整结果及首题实际输入](../../results/n12-v6-ablcJ4g5R3I/validation.md) · [提示构造代码](../../references/llm-tool-use-ft/train_scripts/ablation.py) · [分析脚本](../../references/llm-tool-use-ft/analyze_ablation.py)

## 补充研究与选取理由

此前已比较工具描述、参数示例、工具消息位置、文本协议和分阶段诊断。这次固定 Qwen 原生调用和六个工具定义，改变系统提示的个别段落、位置或结束指令。以下是按研究问题选取的原文，属于针对性文献调查。

|研究与原文位置|启发与实验选择|
|---|---|
|[Zhang 等，OverAct，附录 C.1](https://arxiv.org/pdf/2610.01508)（预印本）|额外访问和必要任务完成可以分开度量。借鉴 Explicit Scope、Minimization，增加 scope，观察多查下降是否伴随漏查增加。N12 不使用其隐私风险分数。|
|[Paturi 等，When Tools Get in the Way，§6.3](https://arxiv.org/pdf/2609.14157)（预印本）|控制工具与解码，只增加工具适用范围指令。N12 保留只读约束，不允许用模型常识代替现场读数。|
|[Qian 等，SMART，ACL Findings 2025](https://aclanthology.org/2025.findings-acl.239/)|工具过度使用与任务完成分开评估。用 stop 检查明确结束和禁止重试能否减少超预算。没有训练 SMARTAgent。|
|[Kim 等，An LLM Compiler for Parallel Function Calling，图 1](https://arxiv.org/pdf/2312.04511)|任务依赖决定能否并行。用 2×2 消融和 priority 检查自然语言规则能否表达依赖关系，不引入其执行器。|
|[Lu 等，Fantastically Ordered Prompts，图 1](https://arxiv.org/pdf/2104.08786)|保持三个示例内容不变，只逆转顺序。原研究为少样本任务；这里只比较两个顺序。|
|[Shi 等，Large Language Models Can Be Easily Distracted by Irrelevant Context](https://arxiv.org/pdf/2302.00093) · [Jaroslawicz 等，How Many Instructions Can LLMs Follow at Once?](https://arxiv.org/pdf/2507.11538)|前者研究无关信息，后者操纵指令密度。移除诊断定义或额外证据规则并交换规则顺序。诊断定义对最终回答有用，删除也缩短上下文，因此不能把变化单独归因于长度。|

## 设计与边界

验证集 200 题、49 场景组，四类各 50 题。条件题有 25 道继续和 25 道停止，只有 6 个场景组、20 种问题文本。与已有 400 题测试结果分开。Frigg RTX PRO 6000 GPU 1，两款官方后训练模型顺序运行，BF16、关闭思考、贪心、批量 16、每轮 256 token、调用上限 6、零重试。计时为每题参与各轮批量生成时间之和，能耗为 GPU 评估阶段积分。没有重复测量硬件波动，不能推断 Jetson 单请求耗时。

- zero、minimal、full 分别复跑无额外系统指令、短提示和完整 v2。其余均以 full 为参照。
- no_diagnosis 删除状态定义段，no_grounding 删除额外反偏置和证据规则段，基础字段、只读要求和证据规则保留。no_examples 删除三个示例，保留最后一句停止提示。
- full、no_parallel、no_conditional、neither 组成四格，仅操作“多指标同时调用”和“条件判断”两条具体指令。示例和末句仍含相关提示，因此测量的是这两行的增量作用。swap_rules 只互换两行，reverse_examples 只反转示例。
- priority、stop、scope 各自只在 full 末尾追加一段。分别强调条件优先、得到结果立即结束、只查明确请求的最少数据。

运行 `./n12 ablate` 在新目录重跑。执行 `./n12 audit n12-v6-ablcJ4g5R3I` 可本地核验 5,600 条生成轨迹和功耗。多重比较未校正。验证集曾用于选 LoRA 检查点和少量提示调试，结果仅用于探索。
