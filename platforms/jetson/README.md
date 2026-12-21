# Orin Nano 部署与验收

目标是比较单请求条件下的完整工具计划、严格成功率和每成功任务板端焦耳。训练保留在 Frigg。板上只部署推理、回放和只读遥测。

[项目首页](../../README.md) · [Agent 子模块](../../Jetson/) · [工作站导出](../workstation/README.md) · [读取已有结果](../../results/closure/overview.md)

## 本地目录与板端命令

在本机运行 `./platforms/jetson/deploy.sh --list` 可离线查看板端脚本清单。部署时脚本直接放在板端 `~/projects/N12/orin/`，例如本地的 `runtime/replay.py` 在板上仍以 `orin/replay.py` 运行。

| 本地目录 | 文件与用途 |
|---|---|
| [deploy.sh](deploy.sh) | 从本机同步脚本、Agent、评分器、提示词和验证及测试集 |
| [service/](service/) | [install.sh](service/install.sh) 安装依赖，[start.sh](service/start.sh) 后台启动，[serve.sh](service/serve.sh) 固定模型服务参数 |
| [runtime/](runtime/) | [check.py](runtime/check.py) 核验输入，[replay.py](runtime/replay.py) 逐题推理和计量，[guard.py](runtime/guard.py) 监控硬件，[size_load.py](runtime/size_load.py) 等待加载完成 |
| [experiments/](experiments/) | [small_q4.sh](experiments/small_q4.sh) 跑 0.6B 4-bit，[q8_queue.py](experiments/q8_queue.py) 跑 8-bit 队列，[closure_run.py](experiments/closure_run.py) 测条件题与复测 |
| 现场与缓存 | [agent_pilot.py](experiments/agent_pilot.py) 测前缀缓存，[live_check.py](experiments/live_check.py) 验证现场故障，[load_probe.cu](experiments/load_probe.cu) 生成受控 GPU 负载 |

只想核对历史数据时，在本地仓库运行 `./n12 verify-report` 即可。

## 重建

在 Mac 的 N12 根目录运行 `./platforms/jetson/deploy.sh`。SSH 别名为 orin，安装在 `~/projects/N12`，无需 sudo。用 `./platforms/jetson/deploy.sh --sync-only` 更新代码与回放数据，不重装依赖。脚本使用文件白名单，不同步训练集、密钥或历史输出。子模块需要本地主仓库所记录的 Jetson 提交。

安装锁定 uv、Python 3.12 系列、Jetson/uv.lock、llama.cpp b12782 源码和 Qwen3 模板。使用 CUDA 12.6 编译 SM87，Ninja 双并发。启动用 `orin/serve.sh`，固定单槽、4096 上下文、F16 KV 和本机 18080 端口。默认权重来自 unsloth/Qwen3-1.7B-GGUF 的 Q4_K_M，文件和模板的 SHA-256 在 install.sh。此文件用于部署验收，正式量化对照要从同一源权重生成各精度。

在板端执行以下命令。已有服务时跳过 start.sh。它使用 nohup，退出 SSH 后继续运行，不注册开机服务。

```bash
cd ~/projects/N12
.venv/bin/python orin/check.py
bash orin/start.sh
.venv/bin/python orin/replay.py --profile base
.venv/bin/python orin/replay.py --profile prompt --cache
.venv/bin/python -m n12_agent 'Check GPU load and power.' --backend local --model-port 18080 --telemetry jetson --profile base --trace
```

确认 `outputs/server-*.log` 的 CUDA 层卸载记录。停止前核对 `outputs/server-18080.pid` 的进程与命令行，避免操作复用的 PID。切换模型时先停止旧服务，再用 `MODEL_PATH` 指定 GGUF，同时给 replay.py 传同一路径的 `--model`。LoRA 必须合并后独立转换，文件名带 lora。原版和 LoRA 的短提示相同。

## 评估约定

- 默认 val 四类各取首题，仅检查流程。每类五题加 `--per-type 5`。正式运行用 `--split test --per-type 0`。一次只运行一个客户端。默认关闭请求间复用，`--cache` 使用同一服务槽的前缀复用，包括同一题后续轮次。开启后记录实际 cache_n，比较前单独重启并对称预热。
- 返回原始文本交给 Frigg 的 _case_steps 解析和打分。固定 6 次工具预算、0 重试、每轮 256 token、温度 0、关闭思考。check.py 比较两个 split 的 SHA-256 以及 Frigg 验证集首题三种提示的 UTF-8 哈希。真实 Agent 的 PydanticAI 调用只做实机连通性检查，不能混入回放成绩。
- 每次生成独立 outputs 目录，含 metadata.json、predictions.jsonl、summary.json。检查记录条数，只有成功结束才写汇总。每题 wall_ms 从首个功率采样到末个采样，含渲染、本地 HTTP、全部推理轮次、模拟工具与评分。total_latency_ms 仅累计 HTTP 时间。截断或功率采集失败中止该轮，不能跳题后报告结果。
- 约每 100 ms 读取 INA3221 的 VDD_IN 电压及电流，mV × mA / 10⁶ 得 W，按单调时钟梯形积分。板端总能耗包含背景功耗，未扣空闲，排除启动、模型哈希计算和题间空档。每成功任务能耗包含失败题，零成功或 Zero 时留空。不能与 Frigg 显卡能耗作同口径比较。

## 缓存对照与 Agent 验收

在板端项目根目录运行。服务端单槽，测量时不要运行第二个推理客户端。以下命令各自独立。

```bash
.venv/bin/python orin/agent_pilot.py
.venv/bin/python -m n12_agent "Check GPU load and power." --backend local --model-port 18080 --cache-mode prefix --profile prompt --telemetry jetson
```

- `replay.py` 支持 `--within`（同题复用）和 `--cache`（跨题前缀复用），均不缓存历史答案或工具返回值。
- `agent_pilot.py` 通过 PydanticAI 跑每类一道固定验证题，轮换三种缓存模式各三轮，记录功率与 token。
- Agent 使用 `--cache-mode off`、`within`、`prefix`；前缀复用适合此处单用户常驻服务，不能当成多租户隔离机制。
