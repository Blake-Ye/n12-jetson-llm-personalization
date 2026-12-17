#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=6
py=../../.venv/bin/python
base=../orin-q4-v6
for v in E1 E2 E3; do
  test -s "$v/model/logs/train_energy_summary.json"
  PYTHONPATH=$base/deps "$py" "$base/llama/convert_hf_to_gguf.py" "$v/model/merged" --outtype bf16 --outfile "$v/bf16.gguf" >"$v/convert.log" 2>&1
  "$base/build/bin/llama-quantize" "$v/bf16.gguf" "$v/q4.gguf" Q4_K_M 8 >"$v/quant.log" 2>&1
done
sha256sum E?/*.gguf "$base"/Qwen3-0.6B-lora{.bf16,-Q4_K_M}.gguf > hashes.txt
"$py" -u conditional_eval.py
