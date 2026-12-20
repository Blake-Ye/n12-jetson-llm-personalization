#!/usr/bin/env bash
# Run from a dedicated Orin with port 18080 free, after staging all six GGUF files.
set -euo pipefail
cd "$(dirname "$0")/.."
dest=${1:?new output directory}
shift
if (( !$# )); then set -- 0.6B 1.7B 4B; fi
mkdir "$dest"
exec 9>runtime/weighted-test.lock
flock -n 9
{
  date -Is
  nvpmodel -q
  cat /etc/nv_tegra_release
  git -C runtime/llama rev-parse HEAD
  sha256sum train_scripts/{eval_sft,plan,ablation,data_prep}.py data/v6/test.jsonl orin/{replay.py,serve.sh}
  free -h
} >"$dest/platform.txt"
.venv/bin/python orin/check.py
models=models/weighted-v6
for size in "$@"; do
  original=tied
  if [[ $size == 4B ]];then original=base;fi
  for kind in "$original" lora; do
    (cd "$models" && sha256sum -c "Qwen3-$size-$kind.sha256")
    cat "$models/Qwen3-$size-$kind.sha256" >>"$dest/models.sha256"
  done
done
stop_server() {
  if [[ -n ${server:-} ]]; then
    kill -TERM "$server" 2>/dev/null || true
    wait "$server" || true
    server=
  fi
}
trap stop_server EXIT
for size in "$@"; do
  for profile in base neither lora; do
    if [[ -n ${ONLY_PROFILE:-} && $profile != "$ONLY_PROFILE" ]]; then continue; fi
    kind=tied
    if [[ $size == 4B ]];then kind=base;fi
    if [[ $profile == lora ]];then kind=lora;fi
    model="$models/Qwen3-$size-$kind-Q4_K_M.gguf"
    run="$dest/$size-$profile"
    echo "$(date -Is) $run"
    MODEL_PATH="$model" ALIAS="Qwen3-$size" bash orin/serve.sh >"$run.server.log" 2>&1 &
    server=$!
    for i in {1..120}; do
      kill -0 "$server"
      if wget -qO- --timeout=2 --tries=1 http://127.0.0.1:18080/health; then break;fi
      sleep 1
    done
    kill -0 "$server"
    .venv/bin/python orin/replay.py --model "$model" --profile "$profile" --split val \
      --per-type 1 --cache --output "$run-val" >"$run-val.log" 2>&1
    sleep 30
    .venv/bin/python orin/replay.py --model "$model" --profile "$profile" --split test \
      --per-type 0 --cache --warm-val --paced --output "$run" >"$run.log" 2>&1
    test "$(wc -l < "$run/predictions.jsonl")" -eq 400
    tail -1 "$run.log"
    stop_server
    sleep 60
  done
done
date -Is
