#!/usr/bin/env bash
# Frigg outputs/<run>, train from the same original backbone for all variants.
set -euo pipefail
export HF_HUB_OFFLINE=1
py=../../.venv/bin/python
for variant in "$@"; do
  data=paired
  flags=()
  case "$variant" in
    E1) ;;
    E2) data=original; flags=(--branch-weighting);;
    E3) flags=(--branch-weighting);;
    *) exit 2;;
  esac
  mkdir "$variant"
  date -Is
  "$py" -u train_scripts/train_lora.py --gpu-index 1 --model-id backbone \
    --data-dir "conditional-v1/$data" --output-dir "$variant/model" --decision-weighting "${flags[@]}" \
    --eval-steps 94 --epochs 3 --lr 1.5e-4 --batch-size 8 --grad-accum 2 --max-length 4096 \
    --save-total-limit 2 >"$variant/train.log" 2>&1
  echo "$variant finished"
done
