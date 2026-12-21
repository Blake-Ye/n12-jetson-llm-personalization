#!/usr/bin/env bash
# Start the local server in the background and save its PID only after it reports ready.
set -euo pipefail
cd "$(dirname "$0")/.."
port=${PORT:-18080}
log="outputs/server-$(date +%s).log"
[[ -x runtime/build/bin/llama-server ]] || { echo "Build llama-server first" >&2; exit 1; }
.venv/bin/python - "$port" <<'PY'
import socket, sys
with socket.socket() as s:
    s.bind(("127.0.0.1", int(sys.argv[1])))
PY
nohup bash orin/serve.sh >"$log" 2>&1 </dev/null &
pid=$!
for i in {1..120}; do
  if ! kill -0 "$pid" 2>/dev/null; then tail -30 "$log"; exit 1; fi
  if wget --timeout=2 --tries=1 -qO- "http://127.0.0.1:$port/health"; then
    echo "$pid" >"outputs/server-$port.pid"
    echo " PID $pid, $log"
    exit 0
  fi
  sleep 1
done
tail -30 "$log"
exit 1
