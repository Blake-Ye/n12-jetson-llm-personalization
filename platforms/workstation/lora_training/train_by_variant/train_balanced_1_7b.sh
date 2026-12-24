#!/usr/bin/env bash
# Start inside the frozen conditional-F95MKzQx workspace on Frigg.
# Train 1.7B Balanced LoRA once, then quantize the same merged weights to 4 and 8 bits.
set -euo pipefail
out=${1:?experiment}
test ! -e "$out/model"
base=../orin-q4-v6
py=../../.venv/bin/python
export HF_HUB_OFFLINE=1 PYTHONPATH="$PWD"
nvidia-smi -i 1 --query-gpu=name --format=csv,noheader | grep 'RTX PRO 6000'
# Record the exact training inputs before fitting the adapter.
sha256sum train_scripts/*.py "$out"/data/* >"$out/inputs.sha256"
date -Is
"$py" -u train_scripts/train_lora.py --gpu-index 1 --model-id ../n12-weighted-17b8nkWam7F/backbone \
  --data-dir "$out/data" --output-dir "$out/model" --decision-weighting --branch-weighting \
  --eval-steps 94 --epochs 3 --lr 1.5e-4 --batch-size 2 --grad-accum 8 --max-length 4096 \
  --save-total-limit 2 >"$out/train.log" 2>&1
date -Is
# Convert once to BF16 so each quantization starts from the same merged weights.
OMP_NUM_THREADS=6 PYTHONPATH=$base/deps "$py" "$base/llama/convert_hf_to_gguf.py" "$out/model/merged" --outtype bf16 --outfile "$out/17-lora-bf16.gguf" >"$out/convert.log" 2>&1
for q in 4 8; do
  type=Q4_K_M
  if [[ $q == 8 ]]; then type=Q8_0; fi
  "$base/build/bin/llama-quantize" "$out/17-lora-bf16.gguf" "$out/17-lora-q$q.gguf" "$type" 8 >"$out/quant$q.log" 2>&1
done
sha256sum "$out"/*.gguf >"$out/hashes.txt"
date -Is
