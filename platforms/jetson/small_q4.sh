#!/usr/bin/env bash
# From the board project root, after staging the two models and the frozen inputs.
set -euo pipefail
out=outputs/06-q4-control
exec 9>runtime/weighted-test.lock
flock -n 9
.venv/bin/python orin/check.py
.venv/bin/python orin/guard.py
.venv/bin/python - <<'PY'
import hashlib, json
from pathlib import Path

out = Path("outputs/06-q4-control")
cfg = json.loads((out/"freeze.json").read_text())
assert cfg["models"] == ["06-e3-q4", "06-e4-q4"]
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
for name in 06-e3-q4 06-e4-q4; do
  if [[ $name == 06-e4-q4 ]]; then sleep 120; fi
  test -z "$(ss -tnH state established sport = :18080)"
  LOCK_HELD=1 bash orin/size_run.sh "$name" test blind
  test -s "$out/$name/summary.json"
  test "$(wc -l <"$out/$name/predictions.jsonl")" -eq 400
  test "$(wc -l <"$out/$name-blind.jsonl")" -eq 200
done
echo "$(date -Is) complete"
