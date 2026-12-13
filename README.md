# N12 · 六工具诊断实验

[对照报告](RESULTS.md) · [1.7B 日志](results/n12-v6-5dt9VGV0/logs/) · [4B 日志](results/n12-v6-4b-8gFQKlVV/logs/) · [v6 清单](references/llm-tool-use-ft/data/v6/manifest.json)

在项目根目录运行。Jetson 是独立 Git 子模块，使用本次记录的提交。在 Jetson 目录执行 uv sync --frozen --group dev 准备本地 Python。Frigg 使用 projects/Lora_Training/.venv，环境锁在 references/llm-tool-use-ft/frigg/。需要物理 GPU 1、已缓存的 Qwen/Qwen3-1.7B；4B 命令从官方仓库下载固定版本。

|命令|用途|
|---|---|
|./n12 build|离线生成 v6，检查数据及评测代码|
|./n12 rawft|从纯预训练 Qwen3-1.7B-Base 训练新 LoRA，按验证分选权重，仅测试短提示词 LoRA|
|./n12 audit n12-v6-rawftDStoxhSX|复核纯预训练底座 LoRA 的能耗、全部回放及评分|
|./n12 detailed|仅用已有 n12-v6-preNJE894XR/backbone 运行 Detailed 提示词，在新目录保存预测和首批 token ID|
|./n12 audit n12-v6-detailzI7zUePO|本地复算 Detailed 实验|
|./n12 pretrained|只推理 Qwen3-1.7B-Base：Zero、Minimal、Full；固定后训练模型的输入协议，使用新目录|
|./n12 audit n12-v6-preNJE894XR|核对三组预训练底座预测和功率采样|
|./n12 audit|本地重放 1.7B 的三组输出，核对得分和电量，不需要 GPU|
|./n12 audit n12-v6-4b-8gFQKlVV|重放 4B 的两组输出|
|./n12 base4b|创建新目录，只测试 Qwen3-4B Base 和 Prompt|
|./n12 zero|使用 Frigg 已有的 1.7B、1.7B 合并 LoRA 和 4B 权重，在新目录评测无 N12 提示词组，不训练|
|./n12 audit n12-v6-zerolPK5l4uI|本地核对无提示词组的输入、预测和能耗|
|./n12 run|创建新目录，1.7B 训练、三组测试、取回、核验|
|./n12 train|只训练 1.7B，输出运行 ID|
|./n12 eval ID|对已训练的 1.7B 做首次测试|
|./n12 collect ID|重新取回该次日志并核验|

每个实验独立保存在 Frigg 的 projects/Lora_Training/outputs/ID 和本地 results/ID。仅 1.7B 有 model/adapter 和 model/merged；本地取回 adapter，权重不入 Git。Jetson 仓库的本地备份在 results/n12-v6-5dt9VGV0/jetson.bundle，未推送时可以从该文件克隆子模块。

无提示词实验复用 n12-v6-5dt9VGV0/model/merged 和 n12-v6-4b-8gFQKlVV/backbone。small 和 large 独立记日志；input_*.txt 是首题模板渲染结果。仅移除项目系统消息，保留原生工具协议；无重试、无格式提醒。诊断和严格成功指标依赖指定 JSON，跨提示词比较时请先看调用计划。

## 设计

两条 LoRA 路线使用同一 v6、短提示词、词表和对话模板。rawft 只从 Frigg 上的 n12-v6-preNJE894XR/backbone 加载模型权重（Qwen/Qwen3-1.7B-Base，版本 ea980cb0a6c2ae4b936e82123acc929f1cec04c1），Qwen/Qwen3-1.7B 只提供分词器和停止符。不要将两种适配器互换底座。将 rawft 适配器移到其他机器时需显式指定上述纯预训练底座；Frigg 的合并模型位于该运行目录的 model/merged。

复算配对对照（在项目根目录）：

```bash
Jetson/.venv/bin/python references/llm-tool-use-ft/compare_lora.py results/n12-v6-rawftDStoxhSX results/n12-v6-5dt9VGV0
# 在 Frigg 保留两组已合并权重时核验标记向量
ssh frigg 'projects/Lora_Training/.venv/bin/python - projects/Lora_Training/outputs/n12-v6-rawftDStoxhSX' < references/llm-tool-use-ft/check_protocol.py
```

- [生成器](references/llm-tool-use-ft/build.py) 从已清理的教师轨迹和六工具规则回放取样，不请求教师 API。保留旧版 sft_qwen3 目录，新版独立存放在 data/v6。训练 1600、验证 200、测试 400，四类各占 25%。测试 244 种不同用户文本、52 个场景组，双/三工具各 50 题，条件继续/停止各 50 题，拒绝写操作/不支持各 50 题。包含 7 个训练未见并行组合的样本，涉及 3 种组合。分组、完整问题文本及快照跨集查重；同一模板的变体仍可能相似。题型均衡不等于七个诊断状态等量或真实流量。
- [训练](references/llm-tool-use-ft/train_scripts/train_lora.py)：Qwen3-1.7B BF16，r=16、alpha=32、dropout=0.05、学习率 2e-4、2 轮、8×2 有效批量 16、种子 42。仅监督助手回合，共 3000 个，无截断。以验证集每类计划准确率与严格成功率的平均值再取四类平均，选择第 376 步（0.825，第一轮 0.810）。测试不参与选优。
- [推理](references/llm-tool-use-ft/train_scripts/eval_sft.py)：同一 RTX PRO 6000，批量 16，关闭思考、贪心、每轮 256 token、最多 6 次工具调用、零重试。Base 和合并后的 LoRA 使用短提示，Prompt 使用 v2。系统、用户、六个工具定义和当前实际调用拿到的观测进入模型，标准答案仅评分可见。
- [评分](Jetson/n12_agent/plan.py)：计划核对工具名、参数、次数、必要顺序；独立工具顺序可换，也允许串行。Macro-F1 对七个状态分别算 F1 后等权平均。严格整题还要求合法 JSON、状态、动作、证据和摘要同时通过。摘要检查为启发式，不能代替人工语义复核。
