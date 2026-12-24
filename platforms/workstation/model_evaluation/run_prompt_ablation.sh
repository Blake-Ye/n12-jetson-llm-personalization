#!/bin/bash
# Compare prompt variants on validation only. The same cases go to 1.7B and 4B.
# In ablation.py, "neither" removes both routing rules and keeps the examples.
set -euo pipefail
export HF_HUB_OFFLINE=1
for size in small large; do
  model=Qwen/Qwen3-1.7B
  if [[ "$size" == large ]]; then model=../n12-v6-4b-8gFQKlVV/backbone; fi
  ../../.venv/bin/python -uB train_scripts/eval_sft.py --base-model "$model" --gpu-index "${GPU_INDEX:-1}" --test-jsonl v6/val.jsonl --eval-batch-size 16 "${1:---ablation}" --logs-dir "$size/logs" > "$size.log" 2>&1
done
