#!/bin/bash
set -euo pipefail
out=$1
shift
exec 9>runtime/weighted-test.lock
flock -n 9
nvpmodel -q |grep 15W
for name in "$@"; do
  case "$name" in
    17-e0-q4) file=models/weighted-v6/Qwen3-1.7B-lora-Q4_K_M.gguf ;;
    17-e3-q4) file=models/follow-80G4wjLA/17-lora-q4.gguf ;;
    17-e3-q8) file=models/follow-80G4wjLA/17-lora-q8.gguf ;;
    *) exit 2 ;;
  esac
  test -z "$(ss -Hln 'sport = :18081')"
  PORT=18081 MODEL_PATH=$file ALIAS=Qwen3-1.7B bash orin/serve.sh >"$out/$name.server.log" 2>&1 &
  pid=$!
  trap 'kill -TERM "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
  for i in {1..120};do
    kill -0 "$pid"
    if wget -qO- --timeout=2 --tries=1 http://127.0.0.1:18081/health; then break; fi
    sleep 1
  done
  .venv/bin/python orin/guard.py .venv/bin/python orin/closure_run.py "$out" "$name" "$file" >"$out/$name.thermal.jsonl"
  kill -TERM "$pid"
  wait "$pid" || true
  trap - EXIT
  sleep 8
done
