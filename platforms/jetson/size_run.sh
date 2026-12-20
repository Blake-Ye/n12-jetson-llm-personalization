#!/usr/bin/env bash
# From the Orin project root. Each task writes a fresh file.
set -euo pipefail
out=outputs/sizes-v1
name=$1
shift
if [[ ${LOCK_HELD:-0} != 1 ]]; then exec 9>runtime/weighted-test.lock; fi
flock -w 14400 9
nvpmodel -q | grep 15W
case "$name" in
  06-e[34]-q4)
    out=outputs/06-q4-control
    model=models/06-q4-control/${name%-*}-lora-q4.gguf
    ALIAS=Qwen3-0.6B
    [[ $* == "test blind" && ! -e $out/$name-init.json ]] || exit 2 ;;
  17-e4-q?) model=models/e4-v1/17-lora-${name##*-}.gguf; ALIAS=Qwen3-1.7B ;;
  06-e3-q8) model=models/follow-80G4wjLA/06-lora-q8.gguf; ALIAS=Qwen3-0.6B ;;
  4b-e0-q4) model=models/weighted-v6/Qwen3-4B-lora-Q4_K_M.gguf; ALIAS=Qwen3-4B ;;
  4b-e[34]-q[48]|06-e4-q8)
    model=models/sizes-v1/${name%-*}-lora-${name##*-}.gguf
    ALIAS=Qwen3-4B
    if [[ $name == 06* ]]; then ALIAS=Qwen3-0.6B; fi ;;
  *) exit 2 ;;
esac
export ALIAS LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
if [[ $model == models/sizes-v1/* || $model == models/06-q4-control/* ]]; then
  (cd "${model%/*}" && sha256sum -c "$name.sha256")
else
  sha=$(awk -v key="$name" '$2==key{print $1}' "$out/existing.sha256")
  echo "$sha  $model"|sha256sum -c -
fi
.venv/bin/python orin/guard.py | tee "$out/$name-init.json"
test -z "$(ss -Hln 'sport = :18081')"
PORT=18081 MODEL_PATH=$model bash orin/serve.sh >"$out/$name-$1.server.log" 2>&1 &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
.venv/bin/python orin/size_load.py "$pid" "$out/$name-init.json" >"$out/$name-load.thermal.jsonl"
kill -0 "$pid"
for task in "$@"; do
  echo "$(date -Is) $name $task"
  case "$task" in
    repeat) cmd=(orin/closure_run.py --repeat-only "$out" "$name" "$model") ;;
    blind) cmd=(orin/closure_run.py --blind-only "$out" "$name" "$model") ;;
    test) cmd=(orin/replay.py --port 18081 --model "$model" --profile lora --split test --per-type 0 --cache --warm-val --paced --output "$out/$name") ;;
    live) cmd=(orin/live_check.py "$out/$name-live.jsonl") ;;
    cache) export PILOT_PORT=18081 PILOT_OUTPUT="$out/$name-cache.jsonl" PILOT_PROFILE=base; cmd=(orin/agent_pilot.py) ;;
    *) exit 2 ;;
  esac
  .venv/bin/python orin/guard.py .venv/bin/python -u "${cmd[@]}" >"$out/$name-$task.thermal.jsonl" 2>"$out/$name-$task.log"
  echo "$(date -Is) done $name $task"
  sleep 12
done
