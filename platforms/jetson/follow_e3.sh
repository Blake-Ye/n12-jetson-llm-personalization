#!/usr/bin/env bash
# Run from ~/projects/N12 on Orin. Only swap the idle, project-owned default server.
set -euo pipefail
out=outputs/${1:?run}
name=${2:?model}
model=models/$1/$name.gguf
run=$out/$name
py=.venv/bin/python
if [[ ${4:-} == replay ]]; then
  alias_name=Qwen3-0.6B
  [[ $name != 17-* ]] || alias_name=Qwen3-1.7B
  MODEL_PATH="$model" ALIAS="$alias_name" bash orin/serve.sh >"$run.server.log" 2>&1 &
  server=$!
  trap 'kill -TERM "$server" 2>/dev/null || true; wait "$server" || true' EXIT
  for i in {1..120}; do
    kill -0 "$server"
    if wget -qO- --timeout=2 --tries=1 http://127.0.0.1:18080/health; then break; fi
    sleep 1
  done
  kill -0 "$server"
  "$py" orin/replay.py --model "$model" --profile lora --split val --per-type 1 --cache --output "$run-val"
  sleep 30
  "$py" orin/replay.py --model "$model" --profile lora --split test --per-type 0 --cache --warm-val --paced --output "$run"
  test "$(wc -l < "$run/predictions.jsonl")" -eq 400
  exit
fi
exec 9>runtime/weighted-test.lock
flock -n 9
test ! -e "$run"
test ! -e "$run-val"
echo "$3  $model" | sha256sum -c -
nvpmodel -q | grep 15W
"$py" orin/check.py
"$py" orin/guard.py
pid=$(cat outputs/server-18080.pid)
test "$(readlink -f "/proc/$pid/cwd")" = "$PWD"
test "$(readlink -f "/proc/$pid/exe")" = "$PWD/runtime/build/bin/llama-server"
grep -qF 'models/Qwen3-1.7B-Q4_K_M.gguf' "/proc/$pid/cmdline"
log=$(readlink -f "/proc/$pid/fd/1")
test $(( $(date +%s) - $(stat -c %Y "$log") )) -ge 60
"$py" - <<'PY'
import urllib.request,json,time
for i in range(2):
    if i: time.sleep(3)
    with urllib.request.urlopen("http://127.0.0.1:18080/slots",timeout=5) as r:
        slots=json.load(r)
        assert len(slots)==1 and not slots[0]['is_processing']
PY
test -z "$(ss -tnH state established sport = :18080)"
test "$(cat outputs/server-18080.pid)" = "$pid"
restore_default() {
  # Closed HTTP connections can keep the port in TIME_WAIT after replay.
  for i in {1..16}; do
    sleep 5
    if ss -Hln "sport = :18080" | grep -q .; then
      echo "Port is occupied, leaving existing listener untouched" >&2
      return 1
    fi
    if bash orin/start.sh 9>&-; then return 0; fi
  done
  return 1
}
kill -TERM "$pid"
trap restore_default EXIT
sleep 5
date -Is
"$py" orin/guard.py bash "$0" "$@" replay >"$run-thermal.jsonl"
date -Is
