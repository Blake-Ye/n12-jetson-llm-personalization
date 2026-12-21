# Jetson 4-bit 补测协议

[4-bit 结果与回本估算](../results/closure/4bit.md) · [主测试逐项指标](../results/closure/metrics.csv) · [条件确认](../results/closure/generalization.csv)

本次追加 Qwen3-0.6B 的 Branch LoRA 和 Balanced LoRA。两者分别沿用原训练检查点，统一采用 Q4_K_M，补齐三个模型尺寸、五种方法的主测试对照。[完整英文论文](../report/paper/N12_paper.pdf)包含全部 4-bit 与 8-bit 对照，原有专题保留此前的实验范围。

|项目|固定设置|
|---|---|
|主测试|v6 的 400 题，四类各 100 题，按原顺序回放|
|条件确认|同一份 [200 题确认集](../results/e4/blind.jsonl)，每个请求都测试应停、应继续两种分支。该题集已用于分析|
|硬件与运行时|Jetson Orin Nano 15 W，llama.cpp b1-b671865，单槽单请求，上下文 4096|
|推理|短指令，前缀缓存开启，独立预热，贪心解码，关闭思考，每轮最多 256 个输出 token，工具上限 6 次，零重试|
|能耗|约每 100 ms 采集 VDD_IN，逐题做梯形积分。计入失败请求。模型加载、预热和冷却排除在单题测量外|
|硬件保护|监测 CPU、GPU 和芯片温度、风扇、过流、可用内存与交换空间。每 25 题暂停，模型间冷却 120 秒|

## 复核现有数据

在仓库根目录运行 `./n12 verify-report`。程序核验模型与题集哈希，按原始输出重放评分并从功率采样复算时间和焦耳数。主测试按 52 个场景组配对，确认集按 100 对请求配对，两者分别统计。确认集不作为新盲测。

## 在同一环境复现

1. 在 Frigg 的 `~/projects/Lora_Training/outputs/conditional-F95MKzQx` 复用 Branch 的 `E3/q4.gguf`。用同一版 `../orin-q4-v6/build/bin/llama-quantize` 将 Balanced 的 `sizes-v1/06-e4/bf16.gguf` 转为 Q4_K_M。两次训练记录与权重指纹见[独立清单](../results/sizes-v1/06-q4-control.json)。
2. 在[已部署的板端](../platforms/jetson/README.md)把两份模型放入 `models/06-q4-control/`，文件名分别为 `06-e3-lora-q4.gguf` 和 `06-e4-lora-q4.gguf`。复制对应的 [06-e3-q4.sha256](../results/sizes-v1/checksums/06-e3-q4.sha256) 和 [06-e4-q4.sha256](../results/sizes-v1/checksums/06-e4-q4.sha256) 至同目录。
3. 在新建的 `outputs/06-q4-control/` 内放置上面的独立清单并命名为 `freeze.json`，再复制条件确认题集为 `blind.jsonl`。保留旧目录时请在独立工作区复现。启动脚本会拒绝混入已有测量。
4. 确认默认模型空闲，进入板端 `~/projects/N12` 执行 [`bash orin/small_q4.sh`](../platforms/jetson/experiments/small_q4.sh)。脚本核验输入后依次运行两个配置，使用本机独立端口 18081，退出时清理由本轮启动的实例。
5. 将每个模型目录、条件结果和监控记录分别归入 [test](../results/sizes-v1/test/)、[confirmation](../results/sizes-v1/confirmation/) 和 [thermal](../results/sizes-v1/thermal/)。本次没有重复训练、现场注入故障或更改评分规则。
