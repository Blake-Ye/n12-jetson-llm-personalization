#!/usr/bin/env bash
# Start only when the project-owned default server has been idle, restore on exit.
set -euo pipefail
[[ $1 == 4b-* ]]
exec 9>runtime/weighted-test.lock
flock -w 14400 9
test -z "$(ss -Hln 'sport = :18081')"
.venv/bin/python orin/check.py
.venv/bin/python orin/guard.py
pid=$(cat outputs/server-18080.pid)
test "$(readlink -f "/proc/$pid/cwd")" = "$PWD"
test "$(readlink -f "/proc/$pid/exe")" = "$PWD/runtime/build/bin/llama-server"
grep -qF 'models/Qwen3-1.7B-Q4_K_M.gguf' "/proc/$pid/cmdline"
log=$(readlink -f "/proc/$pid/fd/1")
test $(( $(date +%s) - $(stat -c %Y "$log") )) -ge 60
.venv/bin/python - <<'PY'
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
  for i in {1..16}; do
    sleep 5
    if ss -Hln 'sport = :18080' | grep -q .; then
      echo 'Leaving occupied port alone' >&2
      return 1
    fi
    if bash orin/start.sh 9>&-; then return 0; fi
  done
  return 1
}
kill -TERM "$pid"
trap restore_default EXIT
sleep 8
.venv/bin/python orin/guard.py
LOCK_HELD=1 bash orin/size_run.sh "$@"
