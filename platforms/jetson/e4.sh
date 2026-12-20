#!/usr/bin/env bash
# Orin, from project root. Keep the default service on 18080 untouched.
set -euo pipefail
out=outputs/e4-v1
exec 9>runtime/weighted-test.lock
flock -w 2400 9
nvpmodel -q | grep 15W
for q in 4 8; do
  name=17-e4-q$q
  model=models/e4-v1/17-lora-q$q.gguf
  test ! -e "$out/$name-blind.jsonl"
  test ! -e "$out/$name"
  hash=$(awk -v n="e4-v1/17-lora-q$q.gguf" '$2==n {print $1}' "$out/hashes.txt")
  echo "$hash  $model" | sha256sum -c -
  test -z "$(ss -Hln 'sport = :18081')"
  .venv/bin/python orin/guard.py
  PORT=18081 MODEL_PATH=$model ALIAS=Qwen3-1.7B bash orin/serve.sh >"$out/$name.server.log" 2>&1 &
  pid=$!
  trap 'kill -TERM "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
  for i in {1..120}; do
    kill -0 "$pid"
    if wget -qO- --timeout=2 --tries=1 http://127.0.0.1:18081/health; then break; fi
    sleep 1
  done
  kill -0 "$pid"
  .venv/bin/python orin/guard.py .venv/bin/python orin/closure_run.py "$out" "$name" "$model" >"$out/$name.thermal.jsonl"
  sleep 30
  .venv/bin/python orin/guard.py .venv/bin/python orin/replay.py --port 18081 --model "$model" --profile lora --split test --per-type 0 --cache --warm-val --paced --output "$out/$name" >"$out/$name-test.thermal.jsonl" 2>"$out/$name-test.log"
  test "$(wc -l < "$out/$name/predictions.jsonl")" -eq 400
  kill -TERM "$pid"
  wait "$pid" || true
  trap - EXIT
  date -Is
  sleep 15
done
echo completed
