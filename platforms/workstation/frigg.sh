#!/bin/bash
# Every training run gets its own working directory on Frigg.
set -euo pipefail
cd "$(dirname "$0")/../.."
root=$PWD
py="$root/Jetson/.venv/bin/python"
cd platforms/workstation
run_id=${2:-}
if [[ -n "$run_id" && ! "$run_id" =~ ^n12-v6-(4b-)?[a-zA-Z0-9]+$ ]]; then
  echo "Expected n12-v6-<id>" >&2
  exit 2
fi
remote=projects/Lora_Training/outputs
build() {
  "$py" -B build.py
  "$py" -B -m pytest -q -p no:cacheprovider tests
}
prepare() {
  path=$(ssh frigg "mktemp -d $remote/n12-v6-${1:-}XXXXXXXX")
  run_id=${path##*/}
  [[ "$run_id" =~ ^n12-v6-(4b-)?[a-zA-Z0-9]+$ ]]
  echo "Run: $run_id"
  rsync -azL --exclude __pycache__ train_scripts prompts data/v6 "frigg:$path/"
}
train() {
  prepare
  ssh frigg "cd $path && HF_HUB_OFFLINE=1 ../../.venv/bin/python -uB train_scripts/train_lora.py --gpu-index 1 --data-dir v6 --output-dir model --batch-size 8 --grad-accum 2 --max-length 4096"
}
collect() {
  local dst="$root/results/${run_id:?missing run id}"
  mkdir -p "$dst"
  if [[ "$run_id" == n12-v6-abl* ]]; then
    rsync -az "frigg:$remote/$run_id/small" "frigg:$remote/$run_id/large" "$dst/"
    audit_pair "$dst"
    return
  elif [[ "$run_id" == n12-v6-4b-* ]]; then
    rsync -az "frigg:$remote/$run_id/logs" "$dst/"
  else
    rsync -az "frigg:$remote/$run_id/model/logs" "frigg:$remote/$run_id/model/adapter" "$dst/"
  fi
  "$py" -B audit.py "$dst"
}
audit_pair() {
  "$py" -B audit.py "$1/small"
  "$py" -B audit.py "$1/large"
  if [[ "$1" == */n12-v6-abl* ]]; then
    "$py" -B analyze_ablation.py "$1" | tee "$1/validation.md"
  fi
}
evaluate() {
  [[ "$run_id" != n12-v6-abl* ]] || { echo "Use ./n12 ablate" >&2; exit 2; }
  [[ "$run_id" != n12-v6-4b-* ]] || { echo 'Use ./n12 base4b' >&2; exit 2; }
  local path="$remote/${run_id:?missing run id}"
  ssh frigg "cd $path && test ! -f model/logs/eval_summary.json && HF_HUB_OFFLINE=1 ../../.venv/bin/python -uB train_scripts/eval_sft.py --gpu-index 1 --test-jsonl v6/test.jsonl --lora-merged model/merged --logs-dir model/logs --eval-batch-size 16"
  collect
}
case "${1:-}" in
  ablate)
    prepare abl
    ssh frigg "cd $path && bash train_scripts/run_ablation.sh"
    collect
    ;;
  metrics) "$py" -B main_metrics.py ;;
  base4b)
    build
    prepare 4b-
    ssh frigg "cd $path && ../../.venv/bin/hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c --local-dir backbone && HF_HUB_OFFLINE=1 ../../.venv/bin/python -uB train_scripts/eval_sft.py --gpu-index 1 --base-model backbone --test-jsonl v6/test.jsonl --logs-dir logs --eval-batch-size 16 --profiles base prompt"
    collect
    ;;
  run) build; train; evaluate ;;
  build) build ;;
  train) train ;;
  eval) evaluate ;;
  collect) collect ;;
  audit)
    if [[ "$run_id" == n12-v6-abl* ]]; then
      audit_pair "$root/results/$run_id"
    else
      "$py" -B audit.py "$root/results/${run_id:-n12-v6-5dt9VGV0}"
    fi ;;
  *) echo "See ./n12 help" >&2; exit 2 ;;
esac
