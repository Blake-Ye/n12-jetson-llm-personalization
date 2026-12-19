#!/usr/bin/env bash
set -euo pipefail
out=outputs/sizes-v1
# Reproduce the complete series on a fresh board workspace, including the
# three blocks that were launched separately in the original measurement.
for file in "$out"/{freeze.json,existing.sha256,blind.jsonl} outputs/closure/load_probe models/sizes-v1/{06-e4-q8,4b-e3-q4,4b-e4-q4,4b-e4-q8}.sha256; do
  [[ -s $file ]] || { echo "Missing $file" >&2; exit 1; }
done
if compgen -G "$out/*-q[48]*" >/dev/null; then
  echo "Refusing to mix runs in $out" >&2
  exit 1
fi
bash orin/size_run.sh 17-e4-q4 repeat
bash orin/size_run.sh 17-e4-q8 repeat live cache
bash orin/size_run.sh 06-e3-q8 blind repeat live cache
for model in 06-e4-q8 4b-e0-q4 4b-e3-q4 4b-e4-q4 4b-e4-q8; do
  echo "$(date -Is) starting $model"
  case "$model" in
    06-e4-q8) bash orin/size_run.sh "$model" test blind repeat live cache ;;
    4b-e0-q4) bash orin/size_large.sh "$model" blind repeat live cache ;;
    4b-e3-q4|4b-e4-q8) bash orin/size_large.sh "$model" test blind ;;
    4b-e4-q4) bash orin/size_large.sh "$model" test blind repeat live cache ;;
  esac
  echo "$(date -Is) completed $model"
  sleep 120
done
echo finished
