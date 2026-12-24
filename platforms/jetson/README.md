# Jetson Orin Nano · Deployment and evaluation

[Project](../../README.md) · [Agent](agent_and_chat/) · [Results](../../results/closure/precision.csv)

## Deployment

From the repository root, `./platforms/jetson/deploy.sh` connects to the SSH alias `orin` and installs under `~/projects/N12`. `--sync-only` updates code, prompts and evaluation inputs without installing dependencies or transferring GGUF weights. `--list` prints the board script list locally.

The installer pins llama.cpp b12782, the Qwen3 template and the stock 1.7B Q4 model. The board uses one slot, 4,096 tokens and F16 KV cache. Service, runtime and experiment scripts share the deployed `orin/` directory.

On the board, `start.sh` is for an idle port with no running server.

```bash
cd ~/projects/N12
.venv/bin/python orin/check.py
bash orin/start.sh
./chat status
./chat
```

## Chat

| Command | Description |
|---|---|
| `./chat list` | List 27 presets and additional GGUF files. |
| `./chat models`, `/models` | Select with arrows or a numeric ID. Enter applies, Esc cancels. |
| `./chat use 2`, `./chat 2` | Switch and return to the shell, or switch and open chat. |
| `/m 2`, `/m 1.7b-q8` | Select 1.7B Balanced LoRA Q8. |
| `/tools`, `/status` | List probes and check settings. |
| `/chain`, `/last`, `/again` | Replay calls, inspect readings or rerun the question. |
| `/trace off`, `/trace on` | Hide or show calls grouped by round. |
| `/clear`, `/quit` | Clear the session or exit. |

`./chat --plain` uses line input. `--pid`, `--health-port`, `--health-path` and `--log-path` identify the monitored application. `--log` appends diagnostic records. Evidence IDs match each request to its result even when parallel probes finish out of order.

## Model presets

| ID | Shortcut | Variant |
|---|---|---|
| 1, 2, 3 | `0.6b-q8`, `1.7b-q8`, `4b-q4` | Balanced LoRA |
| 4, 5, 6 | `0.6b-q4`, `1.7b-q4`, `4b-q8` | Balanced LoRA |
| 7 | `1.7b-base-q4` | Stock download |
| 8–13 | `0.6b-branch-q4` … `4b-branch-q8` | Branch LoRA |
| 14–19 | `0.6b-standard-q4` … `4b-standard-q8` | Standard LoRA |
| 20–25 | `0.6b-reference-q4` … `4b-reference-q8` | Paper Base and Prompt weights |
| 26–27 | `0.6b-legacy-q4`, `1.7b-legacy-q4` | Legacy Base |

IDs 8–25 follow size order (0.6B, 1.7B, 4B), Q4 before Q8. `Missing` means the file is absent. `Unconfigured` means the file has no loading preset. A switch checks ownership, idle state and the experiment lock, then restarts the shared service. A failed load triggers an attempt to restore the previous model. 4B Q8 requires 6,050 MiB of available RAM.

## Evaluation

The interactive `/profile prompt` uses the full prompt. The paper’s Prompt baseline uses `orin/replay.py --profile neither` with reference weights. Changing a profile does not reload weights. The `--model` path for replay must match the resident GGUF.

| Setting | Description |
|---|---|
| `orin/replay.py` | Default: one validation case per task type. `--split test --per-type 0` selects all 400 test cases. |
| `--within`, `--cache` | Reuse a prefix within one query or across queries. Default: no reuse. |
| `--warm-val`, `--paced` | Warm up on validation data and cool between blocks. |
| `wall_ms` | First to last power sample, including rendering, HTTP, tool replay and scoring. |
| `board_j` | Trapezoidal integral of whole-board VDD_IN power, sampled about every 100 ms. |

The replay budget is six calls, no retries and 256 generated tokens per turn at temperature zero. Port 18080 serves chat; isolated experiments use 18081. Output files are `metadata.json`, `predictions.jsonl` and `summary.json`.

## Files

### `platforms/jetson/`

| File | Description |
|---|---|
| [chat](chat) | Open the board CLI or run a model command. |
| [deploy.sh](deploy.sh) | Sync runtime code, prompts and evaluation inputs; optionally install dependencies. |

### `platforms/jetson/service/`

| File | Description |
|---|---|
| [install.sh](service/install.sh) | Install the Python environment, llama.cpp, model and template. |
| [start.sh](service/start.sh) | Start the default server and save its PID after the health check. |
| [serve.sh](service/serve.sh) | Run llama-server with the selected weights and fixed context and cache settings. |
| [model_switch.py](service/model_switch.py) | Resolve presets and verify the server and memory before switching. Attempt rollback on failure. |

### `platforms/jetson/runtime/`

| File | Description |
|---|---|
| [check.py](runtime/check.py) | Verify split hashes, initial prompts and the board power sensor. |
| [guard.py](runtime/guard.py) | Monitor temperature, memory, swap, fan and overcurrent limits. |
| [size_load.py](runtime/size_load.py) | Watch process health and hardware while an experiment model loads. |
| [replay.py](runtime/replay.py) | Run closed-loop evaluation and integrate board power per query. |

### `platforms/jetson/experiments/`

| File | Description |
|---|---|
| [agent_pilot.py](experiments/agent_pilot.py) | Compare no cache, within-query and cross-query prefix reuse. |
| [closure_run.py](experiments/closure_run.py) | Run conditional confirmation pairs or repeat a fixed test subset. |
| [live_check.py](experiments/live_check.py) | Record control probes and agent responses under six live conditions. |
| [load_probe.cu](experiments/load_probe.cu) | Generate a time-limited CUDA workload for live GPU checks. |
| [q8_queue.py](experiments/q8_queue.py) | Run the frozen Q8 test and confirmation queue one model at a time. |
| [small_q4.sh](experiments/small_q4.sh) | Compare 0.6B Branch and Balanced LoRA at Q4. |

### `platforms/jetson/tests/`

| File | Description |
|---|---|
| [test_model_switch.py](tests/test_model_switch.py) | Test preset IDs, menu navigation, memory checks and recovery offline. |
