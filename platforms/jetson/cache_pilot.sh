#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=$(mktemp -d outputs/cache-XXXXXXXX)
echo "$out"
for mode in off within cache within cache off cache off within; do
  flags=()
  if [[ "$mode" != off ]]; then flags+=("--$mode"); fi
  echo "Starting $mode" | tee -a "$out/run.log"
  .venv/bin/python -u orin/replay.py --profile prompt --cache-pilot "${flags[@]}" | tee -a "$out/run.log"
  id=$(awk '/^prompt-val-/ {id=$1} END {print id}' "$out/run.log")
  [[ "$id" == prompt-val-* && -s "outputs/$id/summary.json" ]]
  mv "outputs/$id" "$out/"
done
