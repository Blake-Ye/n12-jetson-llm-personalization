# Jetson Orin Nano · Deployment and evaluation / 部署与评测

[Project](../../README.md) · [项目首页](../../README.zh-CN.md) · [Agent](agent_and_chat/) · [Results / 结果](../../results/closure/precision.csv)

## Deployment / 部署

From the repository root, `./platforms/jetson/deploy.sh` connects to the SSH alias `orin` and installs under `~/projects/N12`. `--sync-only` updates code, prompts and evaluation inputs without installing dependencies or transferring GGUF weights. `--list` prints the board script list locally.

在仓库根目录运行 `./platforms/jetson/deploy.sh`，通过 SSH 别名 `orin` 安装至 `~/projects/N12`。`--sync-only` 只同步代码、提示词与评测输入，不安装依赖或传输权重。`--list` 在本地列出板端脚本。

The installer pins llama.cpp b12782, the Qwen3 template and the stock 1.7B Q4 model. The board uses one slot, 4,096 tokens and F16 KV cache. Service, runtime and experiment scripts share the deployed `orin/` directory.

安装脚本固定 llama.cpp b12782、Qwen3 模板与原版 1.7B Q4 权重。服务使用单槽、4,096 token 上下文及 F16 KV 缓存。服务、运行和实验脚本在板端统一放入 `orin/`。

On the board, `start.sh` is for an idle port with no running server. / 在板端执行；只有尚未启动服务且端口空闲时才运行 `start.sh`。

```bash
cd ~/projects/N12
.venv/bin/python orin/check.py
bash orin/start.sh
./chat status
./chat
```

## Chat / 对话命令

| Command / 命令 | English | 中文 |
|---|---|---|
| `./chat list` | List 27 presets and additional GGUF files. | 列出 27 个预设和额外发现的 GGUF 文件。 |
| `./chat models`, `/models` | Select with arrows or a numeric ID. Enter applies, Esc cancels. | 方向键或编号选择，Enter 确认，Esc 取消。 |
| `./chat use 2`, `./chat 2` | Switch and return to the shell, or switch and open chat. | 前者切换后返回终端，后者切换后进入对话。 |
| `/m 2`, `/m 1.7b-q8` | Select 1.7B Balanced LoRA Q8. | 切换到 1.7B Balanced LoRA Q8。 |
| `/tools`, `/status` | List probes and check settings. | 列出工具、缺失的参数和当前配置。 |
| `/chain`, `/last`, `/again` | Replay calls, inspect readings or rerun the question. | 回看调用、查看读数或重新执行。 |
| `/trace off`, `/trace on` | Hide or show calls grouped by round. | 关闭或开启按轮次记录的调用链。 |
| `/clear`, `/quit` | Clear the session or exit. | 清空会话或退出。 |

`./chat --plain` uses line input. `--pid`, `--health-port`, `--health-path` and `--log-path` identify the monitored application. `--log` appends diagnostic records. Evidence IDs match each request to its result even when parallel probes finish out of order.

`./chat --plain` 使用单行输入。`--pid`、`--health-port`、`--health-path` 和 `--log-path` 指定被监测应用，`--log` 追加诊断记录。并行工具可能先后返回，证据编号将结果对应到原调用。

## Model presets / 模型预设

| ID | Shortcut / 快捷名 | Variant / 版本 |
|---|---|---|
| 1, 2, 3 | `0.6b-q8`, `1.7b-q8`, `4b-q4` | Balanced LoRA |
| 4, 5, 6 | `0.6b-q4`, `1.7b-q4`, `4b-q8` | Balanced LoRA |
| 7 | `1.7b-base-q4` | Stock download / 安装脚本下载的原版 |
| 8–13 | `0.6b-branch-q4` … `4b-branch-q8` | Branch LoRA |
| 14–19 | `0.6b-standard-q4` … `4b-standard-q8` | Standard LoRA |
| 20–25 | `0.6b-reference-q4` … `4b-reference-q8` | Paper Base and Prompt weights / 论文两种提示共用权重 |
| 26–27 | `0.6b-legacy-q4`, `1.7b-legacy-q4` | Legacy Base / 早期基线 |

IDs 8–25 follow size order (0.6B, 1.7B, 4B), Q4 before Q8. `Missing` means the file is absent. `Unconfigured` means the file has no loading preset. A switch checks ownership, idle state and the experiment lock, then restarts the shared service. A failed load triggers an attempt to restore the previous model. 4B Q8 requires 6,050 MiB of available RAM.

编号 8–25 各组按 0.6B、1.7B、4B 排列，同尺寸先 Q4 后 Q8。`Missing` 表示未安装，`Unconfigured` 表示文件没有加载预设。切换前检查进程归属、空闲状态和实验锁，随后重启共享服务。加载失败时尝试恢复原模型。4B Q8 要求可用内存达到 6,050 MiB。

## Evaluation / 评测

The interactive `/profile prompt` uses the full prompt. The paper’s Prompt baseline uses `orin/replay.py --profile neither` with reference weights. Changing a profile does not reload weights. The `--model` path for replay must match the resident GGUF.

交互命令 `/profile prompt` 使用完整提示。论文的 Prompt 基线使用参考权重和 `orin/replay.py --profile neither`。切换提示配置不会替换权重。回放参数 `--model` 必须与当前加载的 GGUF 路径相符。

| Setting / 设置 | English | 中文 |
|---|---|---|
| `orin/replay.py` | Default: one validation case per task type. `--split test --per-type 0` selects all 400 test cases. | 默认每类取一道验证题；左列参数选择全部 400 道测试题。 |
| `--within`, `--cache` | Reuse a prefix within one query or across queries. Default: no reuse. | 分别为题内复用、跨题前缀复用，默认关闭。 |
| `--warm-val`, `--paced` | Warm up on validation data and cool between blocks. | 验证题预热，分段冷却。 |
| `wall_ms` | First to last power sample, including rendering, HTTP, tool replay and scoring. | 首末功率采样之间的时长，含渲染、HTTP、工具回放与评分。 |
| `board_j` | Trapezoidal integral of whole-board VDD_IN power, sampled about every 100 ms. | 约每 100 ms 读取一次整板 VDD_IN 功率，以梯形法积分，未扣空闲功率。 |

The replay budget is six calls, no retries and 256 generated tokens per turn at temperature zero. Port 18080 serves chat; isolated experiments use 18081. Output files are `metadata.json`, `predictions.jsonl` and `summary.json`.

回放最多调用六次工具，不重试。每轮最多生成 256 个 token，温度为零。对话使用 18080 端口，独立实验使用 18081。输出分别为配置、逐题日志和汇总。

## Files / 文件索引

### `platforms/jetson/`

| File / 文件 | English | 中文 |
|---|---|---|
| [chat](chat) | Open the board CLI or run a model command. | 在板端进入英文对话窗口，或执行 models、list、status、use。 |
| [deploy.sh](deploy.sh) | Sync runtime code, prompts and evaluation inputs; optionally install dependencies. | 将运行代码、提示词及验证和测试数据同步到 Jetson，可选安装依赖。 |

### `platforms/jetson/service/`

| File / 文件 | English | 中文 |
|---|---|---|
| [install.sh](service/install.sh) | Install the Python environment, llama.cpp, model and template. | 准备 Python 依赖、llama.cpp、模型和聊天模板。 |
| [start.sh](service/start.sh) | Start the default server and save its PID after the health check. | 在后台启动日常服务，健康检查通过后保存 PID。 |
| [serve.sh](service/serve.sh) | Run llama-server with the selected weights and fixed context and cache settings. | 指定 GGUF、端口、上下文与缓存参数，前台运行 llama-server。 |
| [model_switch.py](service/model_switch.py) | Resolve presets and verify the server and memory before switching. Attempt rollback on failure. | 把编号或简称映射到权重，检查进程与内存，切换失败时尝试恢复原模型。 |

### `platforms/jetson/runtime/`

| File / 文件 | English | 中文 |
|---|---|---|
| [check.py](runtime/check.py) | Verify split hashes, initial prompts and the board power sensor. | 比对数据哈希与首轮提示，确认能读取整板功率。 |
| [guard.py](runtime/guard.py) | Monitor temperature, memory, swap, fan and overcurrent limits. | 监控温度、可用内存、交换空间、风扇和过流计数，超限时停止受管实验。 |
| [size_load.py](runtime/size_load.py) | Watch process health and hardware while an experiment model loads. | 在实验模型加载期间检查进程、硬件状态和服务就绪信号。 |
| [replay.py](runtime/replay.py) | Run closed-loop evaluation and integrate board power per query. | 将模型回复交回评分器，逐题测量延迟并对整板功率积分。 |

### `platforms/jetson/experiments/`

| File / 文件 | English | 中文 |
|---|---|---|
| [agent_pilot.py](experiments/agent_pilot.py) | Compare no cache, within-query and cross-query prefix reuse. | 在 Agent 上轮换关闭缓存、题内复用和跨题前缀复用三种策略。 |
| [closure_run.py](experiments/closure_run.py) | Run conditional confirmation pairs or repeat a fixed test subset. | 执行成对条件确认题或固定测试题的重复测量。 |
| [live_check.py](experiments/live_check.py) | Record control probes and agent responses under six live conditions. | 临时建立六种现场条件，分别记录独立探针和 Agent 的结果。 |
| [load_probe.cu](experiments/load_probe.cu) | Generate a time-limited CUDA workload for live GPU checks. | 为现场 GPU 实验生成限时 CUDA 负载。 |
| [q8_queue.py](experiments/q8_queue.py) | Run the frozen Q8 test and confirmation queue one model at a time. | 依据冻结清单逐个加载 Q8 模型并运行主测和指定确认集。 |
| [small_q4.sh](experiments/small_q4.sh) | Compare 0.6B Branch and Balanced LoRA at Q4. | 运行 0.6B Branch 与 Balanced 的 Q4 对照实验。 |

### `platforms/jetson/tests/`

| File / 文件 | English | 中文 |
|---|---|---|
| [test_model_switch.py](tests/test_model_switch.py) | Test preset IDs, menu navigation, memory checks and recovery offline. | 离线检查模型编号、选择菜单、内存等待和切换保护。 |
