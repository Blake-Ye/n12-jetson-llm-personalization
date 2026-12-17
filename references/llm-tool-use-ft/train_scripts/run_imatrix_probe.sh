#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)"
export HF_HUB_OFFLINE=1
nvidia-smi -i 1 --query-gpu=name --format=csv,noheader | grep "RTX PRO 6000"
py=../../.venv/bin/python
"$py" imatrix_probe.py calibrate
cuda/bin/llama-imatrix -m Qwen3-0.6B-lora.bf16.gguf -f probe06/calibration.txt -o probe06/imatrix.gguf --no-ppl --parse-special -ngl 99 -c 2048 -b 512 >probe06/imatrix.log 2>&1
build/bin/llama-quantize --imatrix probe06/imatrix.gguf Qwen3-0.6B-lora.bf16.gguf Qwen3-0.6B-lora-imat-Q4_K_M.gguf Q4_K_M 8 >probe06/quant.log 2>&1
sha256sum Qwen3-0.6B-lora*.gguf probe06/{imatrix.gguf,calibration.txt} >probe06/hashes.txt
for key in bf16 q4 imat;do "$py" imatrix_probe.py "$key"; done
for key in imat q4 bf16;do "$py" imatrix_probe.py "$key" test; done
