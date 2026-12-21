# Jetson 全量 8-bit 复测

[配对结果](../closure/8bit.md) · [模型和输入清单](freeze.json) · [权重来源](weights.sha256) · [记录校验值](files.sha256)

2026-12-21，15 组主集各 400 题，7 组条件确认各 200 题。使用原有 LoRA 合并权重，未重新训练。Base 和 Prompt 在同一尺寸共用权重。每组目录保存配置、逐题记录和汇总，名称末尾带 blind 的文件沿用历史命名，内容为既有确认集。每题的 VDD_IN 样本保存在逐题记录中。thermal 文件单独记录硬件状态。

首次进入 4B 前内存检查停止了队列，尚未加载 4B。默认服务恢复后，仅对 4B 续跑，增加等待内存回收和复核权重的步骤。加载阈值仍为 6,050 MiB，运行最低余量为 700 MiB。两批使用相同模型服务参数。实验结束已恢复板端默认服务。

## 复核和复现

在仓库根目录执行 `./n12 verify-report` 即可离线复核。模型文件不随仓库分发。再次上板需按 [Jetson 部署说明](../../platforms/jetson/README.md) 准备独立工作目录和模型，并保证默认服务空闲。

1. 在保留原始 BF16 的工作站 outputs 目录执行 [导出脚本](../../platforms/workstation/train_scripts/export_q8.sh)。已有的五份 8-bit 权重直接按清单复用。
2. 将清单中的模型放到板端对应路径，将 freeze.json 和 [确认集](../e4/blind.jsonl) 复制到板端空的 outputs/jetson-q8 目录。部署 [队列脚本](../../platforms/jetson/experiments/q8_queue.py) 到板端 orin 目录。
3. 在板端项目根目录执行 `.venv/bin/python -u orin/q8_queue.py`。可追加清单中的组名仅跑所选配置。脚本拒绝覆盖已启动的组，独占实验锁，暂时释放经检查空闲的项目默认服务，结束时尝试恢复。安全检查未通过时先核实设备状态。
