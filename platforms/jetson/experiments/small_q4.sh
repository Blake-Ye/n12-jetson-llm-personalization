#!/usr/bin/env bash
# From the board project root, after staging the two models and the frozen inputs.
# Test 4-bit 0.6B Branch (e3) and Balanced (e4) LoRA on the main and confirmation sets.
set -euo pipefail
out=outputs/06-q4-control
exec 9>runtime/weighted-test.lock
flock -n 9
nvpmodel -q | grep -q 15W
.venv/bin/python orin/check.py
.venv/bin/python orin/guard.py
.venv/bin/python - <<'PY'
import hashlib, json
from pathlib import Path

out = Path("outputs/06-q4-control")
cfg = json.loads((out/"freeze.json").read_text())
assert cfg["models"] == ["06-e3-q4", "06-e4-q4"]
assert set(cfg["weights"]) == set(cfg["models"])
for path, digest in [(out/"blind.jsonl", cfg["sha"]),
                     (Path("data/v6/test.jsonl"), cfg["test_sha256"]),
                     (Path("prompts/base.md"), cfg["prompt_sha256"])]:
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, path
for name, weights in cfg["weights"].items():
    model = Path("models/06-q4-control") / (name[:-3] + "-lora-q4.gguf")
    with model.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == weights["model_sha256"]
    assert not list(out.glob(name+"*")), f"Existing run {name}"
PY
# This experiment uses only the isolated server. Leave the default service alone.
run_model() (
  local name=$1 model="models/06-q4-control/${1%-*}-lora-q4.gguf"
  local py=.venv/bin/python
  test -z "$(ss -Hln 'sport = :18081')"
  (cd models/06-q4-control && sha256sum -c "$name.sha256")
  "$py" orin/guard.py | tee "$out/$name-init.json"
  PORT=18081 MODEL_PATH="$model" ALIAS=Qwen3-0.6B bash orin/serve.sh >"$out/$name-test.server.log" 2>&1 &
  pid=$!
  trap 'kill -TERM "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT
  "$py" orin/size_load.py "$pid" "$out/$name-init.json" >"$out/$name-load.thermal.jsonl"
  kill -0 "$pid"
  "$py" orin/guard.py "$py" -u orin/replay.py --port 18081 --model "$model" --profile lora \
    --split test --per-type 0 --cache --warm-val --paced --output "$out/$name" \
    >"$out/$name-test.thermal.jsonl" 2>"$out/$name-test.log"
  sleep 12
  "$py" orin/guard.py "$py" -u orin/closure_run.py --blind-only "$out" "$name" "$model" \
    >"$out/$name-blind.thermal.jsonl" 2>"$out/$name-blind.log"
  sleep 12
)
for name in 06-e3-q4 06-e4-q4; do
  if [[ $name == 06-e4-q4 ]]; then sleep 120; fi
  test -z "$(ss -tnH state established sport = :18080)"
  run_model "$name"
  test -s "$out/$name/summary.json"
  test "$(wc -l <"$out/$name/predictions.jsonl")" -eq 400
  test "$(wc -l <"$out/$name-blind.jsonl")" -eq 200
done
echo "$(date +%Y-%m-%dT%H:%M:%S%z) complete"
