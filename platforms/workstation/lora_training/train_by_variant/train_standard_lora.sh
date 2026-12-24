#!/usr/bin/env bash
# Run in a fresh Frigg output directory with backbone/, v6/, prompts/ and train_scripts/.
set -eu
export HF_HUB_OFFLINE=1
python=../../.venv/bin/python
gpu=${GPU_INDEX:-1}
# All sizes train with the same effective batch size of 16.
batch=2
accum=8
if [[ ${1:-} == --small ]]; then
  batch=8
  accum=2
fi
# Standard LoRA gives extra weight to tool names, arguments, status and action codes.
"$python" -u train_scripts/train_lora.py --gpu-index "$gpu" --model-id backbone \
  --data-dir v6 --output-dir model --decision-weighting --eval-steps 94 \
  --epochs 3 --lr 1.5e-4 --batch-size "$batch" --grad-accum "$accum" --max-length 4096 \
  --save-total-limit 2 > train.log 2>&1
# Compare the short prompt, the selected long prompt and Standard LoRA on the same test cases.
"$python" -u train_scripts/eval_sft.py --gpu-index "$gpu" --base-model backbone \
  --lora-merged model/merged --profiles base prompt lora --long-prompt prompts/neither.md \
  --test-jsonl v6/test.jsonl --logs-dir test --eval-batch-size 16 > test.log 2>&1
