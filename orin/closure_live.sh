#!/bin/bash
set -euo pipefail
out=outputs/closure
exec 9>runtime/weighted-test.lock
flock -n 9
test ! -e "$out/live.jsonl"
test -z "$(ss -Hln 'sport = :18081')"
nvpmodel -q | grep 15W
/usr/local/cuda/bin/nvcc -arch=sm_87 -O2 orin/load_probe.cu -o "$out/load_probe"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
file=models/follow-80G4wjLA/17-lora-q8.gguf
sha256sum "$file"
PORT=18081 MODEL_PATH=$file ALIAS=Qwen3-1.7B bash orin/serve.sh >"$out/live.server.log" 2>&1 &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
for i in {1..120};do
  kill -0 "$pid"
  if wget -qO- --timeout=2 --tries=1 http://127.0.0.1:18081/health; then break; fi
  sleep 1
done
.venv/bin/python orin/guard.py .venv/bin/python orin/live_check.py >"$out/live.thermal.jsonl"
