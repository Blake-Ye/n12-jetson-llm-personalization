#!/usr/bin/env bash
# Frigg, from outputs/conditional-F95MKzQx. Same data, selection and budget as E3/E4.
# The run names encode model size (06 or 4b) and LoRA recipe (e3 Branch or e4 Balanced).
set -euo pipefail
base=../orin-q4-v6
py=../../.venv/bin/python
export HF_HUB_OFFLINE=1 PYTHONPATH="$PWD"
nvidia-smi -i 1 --query-gpu=name --format=csv,noheader | grep 'RTX PRO 6000'
for run in "$@"; do
  case "$run" in
    06-e4) model=backbone; batch=8; accum=2; types=(8) ;;
    4b-e3|4b-e4) model=../n12-weighted-4bB6mqWuig/backbone; batch=2; accum=8; types=(4)
        if [[ $run == 4b-e4 ]]; then types+=(8); fi ;;
    *) exit 2 ;;
  esac
  out=sizes-v1/$run
  mkdir "$out"
  data=e4-v1/data
  if [[ $run == 4b-e3 ]]; then data=conditional-v1/paired; fi
  # Record the exact training inputs before fitting the adapter.
  sha256sum train_scripts/*.py "$data"/* "$model"/config.json >"$out/inputs.sha256"
  echo "$(date -Is) $run"
  "$py" -u train_scripts/train_lora.py --gpu-index 1 --model-id "$model" \
    --data-dir "$data" --output-dir "$out/model" --decision-weighting --branch-weighting \
    --eval-steps 94 --epochs 3 --lr 1.5e-4 --batch-size "$batch" --grad-accum "$accum" --max-length 4096 \
    --save-total-limit 2 >"$out/train.log" 2>&1
  # Convert once to BF16 so each quantization starts from the same merged weights.
  OMP_NUM_THREADS=6 PYTHONPATH=$base/deps "$py" "$base/llama/convert_hf_to_gguf.py" "$out/model/merged" --outtype bf16 --outfile "$out/bf16.gguf" >"$out/convert.log" 2>&1
  for q in "${types[@]}"; do
    type=Q4_K_M
    if [[ $q == 8 ]]; then type=Q8_0; fi
    name="$run-lora-q$q.gguf"
    "$base/build/bin/llama-quantize" "$out/bf16.gguf" "$out/$name" "$type" 8 >"$out/quant$q.log" 2>&1
    (cd "$out"; sha256sum "$name" >"q$q.sha256")
  done
  echo "$(date -Is) $run exported"
done
