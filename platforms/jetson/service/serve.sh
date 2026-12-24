#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export LD_LIBRARY_PATH="$PWD/runtime/build/bin:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
# Use one inference slot and fixed F16 KV caches for comparable board runs.
exec runtime/build/bin/llama-server -m "${MODEL_PATH:-models/Qwen3-1.7B-Q4_K_M.gguf}" \
  --alias "${ALIAS:-Qwen3-1.7B}" --host 127.0.0.1 --port "${PORT:-18080}" \
  -c 4096 -np 1 -ngl 99 -fa on -ctk f16 -ctv f16 --cache-ram 0 \
  --no-context-shift --jinja --reasoning-budget 0
