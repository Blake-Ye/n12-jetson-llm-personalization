#!/usr/bin/env bash
set -euo pipefail
out=${1:?new experiment directory}
base=../orin-q4-v6
py=../../.venv/bin/python
export HF_HUB_OFFLINE=1 PYTHONPATH="$PWD"
uuid=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)
nvidia-smi -i 1 --query-gpu=name --format=csv,noheader | grep "RTX PRO 6000"
test ! -e "$out/06-lora-q8.gguf"
"$base/build/bin/llama-quantize" E3/bf16.gguf "$out/06-lora-q8.gguf" Q8_0 8 >"$out/quant06.log" 2>&1
CUDA_VISIBLE_DEVICES="$uuid" "$py" -u "$out/follow_eval.py" "$out" 06
date -Is
"$py" -u train_scripts/train_lora.py --gpu-index 1 --model-id ../n12-weighted-17b8nkWam7F/backbone \
  --data-dir conditional-v1/paired --output-dir "$out/model" --decision-weighting --branch-weighting \
  --eval-steps 94 --epochs 3 --lr 1.5e-4 --batch-size 2 --grad-accum 8 --max-length 4096 \
  --save-total-limit 2 >"$out/train.log" 2>&1
date -Is
OMP_NUM_THREADS=6 PYTHONPATH=$base/deps "$py" "$base/llama/convert_hf_to_gguf.py" "$out/model/merged" --outtype bf16 --outfile "$out/17-lora-bf16.gguf" >"$out/convert.log" 2>&1
"$base/build/bin/llama-quantize" "$out/17-lora-bf16.gguf" "$out/17-lora-q4.gguf" Q4_K_M 8 >"$out/quant17.log" 2>&1
sha256sum "$out"/*.gguf E3/{bf16,q4}.gguf >"$out/hashes.txt"
CUDA_VISIBLE_DEVICES="$uuid" "$py" -u "$out/follow_eval.py" "$out" 17
date -Is
# Exploratory follow-up on the same merged checkpoint.
"$base/build/bin/llama-quantize" "$out/17-lora-bf16.gguf" "$out/17-lora-q8.gguf" Q8_0 8 >"$out/quant17q8.log" 2>&1
sha256sum "$out/17-lora-q8.gguf" >>"$out/hashes.txt"
CUDA_VISIBLE_DEVICES="$uuid" "$py" -u "$out/follow_eval.py" "$out" 17q8
