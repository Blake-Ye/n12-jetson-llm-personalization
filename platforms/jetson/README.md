# Orin Nano 部署与验收

目标是比较单请求条件下的完整工具计划、严格成功率和每成功任务板端焦耳。先[生成数据集](../data_generation/README.md)，Frigg 训练和量化模型，Jetson 运行诊断 Agent、终端对话与实机评测。

[项目首页](../../README.md) · [Agent 子模块](agent_and_chat/) · [工作站导出](../workstation/README.md) · [读取已有结果](../../results/closure/overview.md)

## 本地目录与板端命令

在本机运行 `./platforms/jetson/deploy.sh --list` 可离线查看板端脚本清单。部署时脚本直接放在板端 `~/projects/N12/orin/`，例如本地的 `runtime/replay.py` 在板上仍以 `orin/replay.py` 运行。

[诊断与对话逐文件说明](agent_and_chat/README.md#file-guide) · [诊断核心](agent_and_chat/n12_agent/agent.py) · [对话命令](agent_and_chat/n12_chat/chat_session.py)

## 文件速查

### `platforms/jetson/`

| 文件 | 用途 |
|---|---|
| [chat](chat) | 在板端进入英文对话窗口，或执行 models、list、status、use。 |
| [deploy.sh](deploy.sh) | 将运行代码、提示词及验证和测试数据同步到 Jetson，可选安装依赖。 |

### `platforms/jetson/service/`

| 文件 | 用途 |
|---|---|
| [install.sh](service/install.sh) | 准备 Python 依赖、llama.cpp、模型和聊天模板。 |
| [start.sh](service/start.sh) | 在后台启动日常服务，健康检查通过后保存 PID。 |
| [serve.sh](service/serve.sh) | 指定 GGUF、端口、上下文与缓存参数，前台运行 llama-server。 |
| [model_switch.py](service/model_switch.py) | 把编号或简称映射到权重，检查进程与内存，切换失败时尝试恢复原模型。 |

### `platforms/jetson/runtime/`

| 文件 | 用途 |
|---|---|
| [check.py](runtime/check.py) | 比对数据哈希与首轮提示，确认能读取整板功率。 |
| [guard.py](runtime/guard.py) | 监控温度、可用内存、交换空间、风扇和过流计数，超限时停止受管实验。 |
| [size_load.py](runtime/size_load.py) | 在实验模型加载期间检查进程、硬件状态和服务就绪信号。 |
| [replay.py](runtime/replay.py) | 将模型回复交回评分器，逐题测量延迟并对整板功率积分。 |

### `platforms/jetson/experiments/`

| 文件 | 用途 |
|---|---|
| [agent_pilot.py](experiments/agent_pilot.py) | 在 Agent 上轮换关闭缓存、题内复用和跨题前缀复用三种策略。 |
| [closure_run.py](experiments/closure_run.py) | 执行成对条件确认题或固定测试题的重复测量。 |
| [live_check.py](experiments/live_check.py) | 临时建立六种现场条件，分别记录独立探针和 Agent 的结果。 |
| [load_probe.cu](experiments/load_probe.cu) | 为现场 GPU 实验生成限时 CUDA 负载。 |
| [q8_queue.py](experiments/q8_queue.py) | 依据冻结清单逐个加载 Q8 模型并运行主测和指定确认集。 |
| [small_q4.sh](experiments/small_q4.sh) | 运行 0.6B Branch 与 Balanced 的 Q4 对照实验。 |

### `platforms/jetson/tests/`

| 文件 | 用途 |
|---|---|
| [test_model_switch.py](tests/test_model_switch.py) | 离线检查模型编号、选择菜单、内存等待和切换保护。 |

只想核对历史数据时，在本地仓库运行 `./n12 verify-report` 即可。

## 重建

在 N12 仓库根目录运行 `./platforms/jetson/deploy.sh`。SSH 别名为 orin，安装在 `~/projects/N12`，无需 sudo。用 `./platforms/jetson/deploy.sh --sync-only` 更新代码与回放数据，不重装依赖。脚本从 [v6 数据目录](../data_generation/data/v6/) 只同步 `val.jsonl`、`test.jsonl` 和 `manifest.json` 到板端 `data/v6/`，不同步教师轨迹、训练集、密钥或历史输出。子模块需要本地主仓库所记录的 Jetson 提交。

安装锁定 uv、Python 3.12 系列、agent_and_chat/uv.lock、llama.cpp b12782 源码和 Qwen3 模板。使用 CUDA 12.6 编译 SM87，Ninja 双并发。启动用 `orin/serve.sh`，固定单槽、4096 上下文、F16 KV 和本机 18080 端口。默认权重来自 unsloth/Qwen3-1.7B-GGUF 的 Q4_K_M，文件和模板的 SHA-256 在 install.sh。此文件用于部署验收，正式量化对照要从同一源权重生成各精度。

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

## 对话和模型切换

在已部署的 Jetson 上执行；旧窗口用 `quit` 退出后重新打开。若板上还没有入口，从本机项目根目录运行 `./platforms/jetson/deploy.sh --sync-only`。它不传输 GGUF 文件。

```bash
cd ~/projects/N12
./chat models       # 英文选择菜单；切换后返回 Shell
./chat list         # 仅列出，不进入选择菜单
./chat status       # 核对 18080 服务、别名和模型路径
./chat              # 使用当前权重，实时遥测，prefix 缓存
./chat --plain      # 纯文本终端
```

| 窗口内 | 用途 |
|---|---|
| `/tools`、`how many tools do you have?`、`你有几个工具？` | 本地列出 6 个工具和缺失的目标参数，不发起推理 |
| `/status`、`/models` | 检查配置、打开模型选择菜单。↑↓ 或数字定位，Enter 确认，Esc 或 q 取消 |
| `/m 2` 或 `/model 1.7b-q8` | 切换到 1.7B Balanced Q8，成功后更新别名和提示配置 |
| `/chain` | 回看最近一次诊断的工具链，不重新推理或采集 |
| `/last`、`/again` | 查看上一次诊断的原始证据、用同一问题重新采集 |
| `/trace on`、`/trace off` | 默认实时显示工具调用，启动时可加 `--no-trace` 收起。探测失败仍会显示原因 |
| `/clear`、`/quit` | 清空本次窗口和输入历史、退出。已写入的 JSONL 不受影响 |

方向键 ↑↓ 调出历史，PgUp/PgDn 翻页，Ctrl+U 清空输入。每次诊断独立采集，之前的证据不会自动作为新读数。可先输入 `Check GPU load and power.`。若要探测自己的应用，按实际目标添加 `--pid 1234`、`--health-port 8000 --health-path /health` 或 `--log-path /path/to/service.log`。模型端口不等于被诊断服务的健康端口。用 `--log outputs/requests.jsonl` 保留诊断记录。

**工具链：** 英文窗口中的 `Tool chain · Round` 按模型请求工具的轮次分组。每个调用显示实际参数和证据编号（如 E001），返回时用同一编号标出读数或错误。并发调用的返回顺序可以不同。最终诊断下方列出引用的证据编号。工具目录等本地命令不会覆盖上次诊断。

**直接切换：** Shell 中 `./chat use 2` 切换后返回，`./chat 2` 切换后打开窗口。菜单顶部显示当前范围和总数。用 PgUp/PgDn 翻页，Home/End 跳到首尾，或直接输入完整编号（如 `11`），Backspace 修改，Enter 确认。纯文本模式输入编号或名称，空行取消。重定向输入或输出时，`./chat models` 只显示清单。

编号固定。`Active` 表示正在使用，`Missing` 表示未安装。打开菜单时还会扫描 `models/` 下的 GGUF；未配置的文件列在末尾，标记为 `Unconfigured`，不能直接加载。遇到同名文件（如 `17-lora-q8.gguf`），请使用编号、快捷名或清单对应的完整项目相对路径。

| 编号 | 快捷名 | 版本 |
|---|---|---|
| 1 | `0.6b-q8` | Balanced LoRA |
| 2 | `1.7b-q8` | Balanced LoRA |
| 3 | `4b-q4` | Balanced LoRA |
| 4 | `0.6b-q4` | Balanced LoRA |
| 5 | `1.7b-q4` | Balanced LoRA |
| 6 | `4b-q8` | Balanced LoRA |
| 7 | `1.7b-base-q4` | 安装脚本下载的原版 |
| 8–13 | `0.6b-branch-q4` 至 `4b-branch-q8` | Branch LoRA |
| 14–19 | `0.6b-standard-q4` 至 `4b-standard-q8` | Standard LoRA |
| 20–25 | `0.6b-reference-q4` 至 `4b-reference-q8` | 论文 Base 和 Prompt 共用的权重，默认 base |
| 26–27 | `0.6b-legacy-q4`、`1.7b-legacy-q4` | 旧版 Base |

**如何区分 LoRA：** Standard 使用原始诊断训练集；Branch 用成对样本学习何时停止、何时继续调用工具；Balanced 在 Branch 的基础上均衡不同问法的采样。选中模型时，菜单底部会在空间足够时显示英文说明。

原有短名 `0.6b`、`1.7b`、`4b`、`base` 仍分别指向 1、2、3、7。首次只有原版权重时用 `./chat use 7`。8–25 每组按 0.6B、1.7B、4B 排列，每个尺寸先 Q4 后 Q8。例如 `/m 11` 与 `/m 1.7b-branch-q8` 等效。20–25 加载后可用 `/profile prompt` 切到 Prompt 提示。

诊断工具只读。模型切换由操作员显式触发，在实验锁、进程归属和空闲检查通过后替换本项目的服务；加载失败时尝试恢复原权重。服务由所有客户端共享，评测期间不要切换。若提示已有连接，关闭其他客户端或等连接释放后再试。仅改变 `/profile` 或 `--model` 不会换权重。

**4B Q8 切换：** 卸载旧模型后，系统的 `MemAvailable` 需达到 6050 MiB 才能开始加载。等待期间窗口显示可用量和所需内存。若板上有 Q8 实验清单，程序会在等待时校验目标权重，必要时再读取同尺寸的对照权重供校验，实际只加载选中的模型。等待预算为 60 秒，文件校验和服务启动还可能额外耗时。若看到 `Restored`，用 `./chat status` 确认已恢复的模型。内存不足时可改用同版本的 4B Q4：Balanced 选 3、Branch 选 12、Standard 选 18、论文 Base 选 24。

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
