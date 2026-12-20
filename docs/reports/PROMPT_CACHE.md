# Prompt 修订与 Orin 缓存实测

## 缓存结论

Orin Nano，15 W 模式，Qwen3-1.7B Q4_K_M，F16 KV，单槽、关闭思考、贪心，固定 Prompt v2。缓存只复用计算，不复用答案或历史遥测。建议单用户常驻 Agent 显式指定 `--cache-mode prefix`。任务之间需要重新计算前缀时用 `within`，对照用 `off`。本机服务端口为 18080。

|测量路径|关闭复用|仅同题复用|跨题也复用|
|---|---:|---:|---:|
|完整 Agent 平均 W|10.202|10.271|10.740|
|完整 Agent 每题 J|56.05|42.37|24.82|
|完整 Agent 每题秒|5.494|4.125|2.311|
|完整 Agent 每题实际预填 token|3591.2|2111.5|159.8|
|v6 原生回放每题 J|71.08|51.03|34.82|
|v6 原生回放每题实际预填 token|4302.8|2098.1|325.0|

[Agent 明细](../../results/orin-agent/agent.md)用四题各三轮，三种模式的调用、参数和最终文本逐题一致。跨题复用相对关闭降低 55.7% 每题能耗、57.9% 时间、95.55% 预填计算量，平均功率增加约 5.3%。每题逻辑输入 3591.2，输出 52.8，均未减少。[原生回放](../../results/cache-AYIcjim2/report.md)用八题各三轮，预填减少 92.45%，能耗减少 51.02%。三种模式各有 18 个配对题次输入输出完全一致，单看这些题次能耗减少 52.57%。两表不合并。两组都是小样本热服务，首轮前均另题预热。积分采用 VDD_IN 总功率，不含预热及空档。原生回放先启动采样线程，后续 Agent 测量增加首样本就绪检查。

[接入与复测](../../platforms/jetson/README.md) · [四次真实 GPU 读取](../../results/orin-agent/agent-cache-1797372337051903753.jsonl)。本地服务关闭强制 JSON 语法以允许原生工具调用，最终结构仍由 Pydantic 校验。真实读取检查只验证新鲜工具调用和命中范围。模型偶尔会照抄示例的 55°C。[四个相同读数的配对回放](../../results/orin-agent/examples-1797372461537436498.jsonl)中，去掉示例读数后虚构 55°C 从 3 次降到 0 次，但仍有一次将 15 W 功耗模式当作功率读数。

## 提示词结论

Frigg 验证集 200 题，两种模型、三批实验共 24 个配置，含重复基线。只与同卡同批 v2 对照。预先约定先保证计划正确数、需工具严格成功数不下降，再优先最大化需工具严格成功数。每批的 selected.md 是按规则筛选的候选，不自动替换默认配置。

- [RTX PRO 6000 规则与示例](../../results/n12-v6-refinemLyggsJ5/validation.md)。4B 的 both 需工具严格成功 66→74，但总成功 100→99。若重视总体及条件题，paired 总成功 100→112，条件计划 15→24。1.7B 没有新版本同时过两道门槛。
- [RTX 4090 保留 JSON 规则](../../results/n12-v6-branchmqSeg9XZ/validation.md)。1.7B 的 route_pair 虽通过门槛，超预算 5→25，未推荐部署。
- [去除示例读数](../../results/n12-v6-groundLT1uKE3h/validation.md)。1.7B 的 grounded_short 总成功 63→86，需工具成功 26→38，条件计划 12→10，超预算 5→9。4B 总成功 100→83。新提示可通过 Agent 的 --profile grounded_short 选择。
- [Orin 20 题复核](../../results/orin-agent/board.md)。grounded_short 和 v2 均成功 9 题。仅移除两行规则的 neither 成功 11 题，但条件计划仅 1/5。保留旧默认，不把探索性结果写成正式测试收益。

复核命令为 `./n12 audit n12-v6-refinemLyggsJ5`、`./n12 audit n12-v6-branchmqSeg9XZ`、`./n12 audit n12-v6-groundLT1uKE3h`。板端数据可通过 `python3 platforms/jetson/analyze_agent.py results/orin-agent/agent-pilot-*.jsonl`、`python3 platforms/jetson/analyze_cache.py results/cache-AYIcjim2` 和 `python3 platforms/jetson/compare_board.py results/orin-agent` 复算。
