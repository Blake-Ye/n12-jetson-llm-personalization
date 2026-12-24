# Jetson · Q8 measurements / 8 位量化复测

[Q4 vs Q8 / 配对结果](../closure/8bit.md) · [Manifest / 清单](freeze.json) · [Weights / 权重校验值](weights.sha256) · [Logs / 日志校验值](files.sha256)

On 2026-12-21, 15 configurations each ran 400 test cases. Seven also ran the same 200 conditional confirmation cases. The `blind` suffix is historical. These runs reused existing merged LoRA weights; Base and Prompt share one model per size.

2026 年 12 月 21 日，15 组配置各测 400 题，其中 7 组另测同一批 200 道条件确认题。`blind` 是沿用的文件名。实验复用合并后的 LoRA 权重；同尺寸的 Base 和 Prompt 共用模型。

Each prediction contains the request’s VDD_IN samples. Separate thermal logs record board state. The first batch stopped before loading 4B. The resumed 4B batch retained the 6,050 MiB loading threshold and the same server settings.

逐题日志包含 VDD_IN 采样，硬件状态另存于 thermal 日志。首批在加载 4B 前因内存检查停止。续跑只涉及 4B，加载门槛仍为 6,050 MiB，服务参数不变。

## Reproduction / 复现

`./n12 verify-report` checks the archive offline. Board runs use the [deployment scripts](../../platforms/jetson/README.md) and [Q8 exports](../../platforms/workstation/gguf_export/export_q8.sh). The weights must match the manifest paths. Copy `freeze.json` and [blind.jsonl](../e4/blind.jsonl) into a fresh `outputs/jetson-q8/` on the board.

`./n12 verify-report` 离线核验归档。[板端部署](../../platforms/jetson/README.md)后，按清单路径放置权重。工作站的 [Q8 导出脚本](../../platforms/workstation/gguf_export/export_q8.sh)使用已有 BF16 文件。把清单和条件确认集复制到板端新建的 `outputs/jetson-q8/` 目录。

```bash
cd ~/projects/N12
.venv/bin/python -u orin/q8_queue.py
```

The [queue](../../platforms/jetson/experiments/q8_queue.py) accepts optional run IDs. It locks the experiment, checks that the default server is idle and attempts to restore it afterwards. It rejects previously started runs.

[队列脚本](../../platforms/jetson/experiments/q8_queue.py)可接收指定组名。它独占实验锁，检查默认服务是否空闲，在实验后尝试恢复服务，并拒绝覆盖已启动的组。
