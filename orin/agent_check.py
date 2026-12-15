"""Verify Agent cache scope with fresh telemetry calls on each independent run."""
from pathlib import Path
import json
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from n12_agent.agent import run_diagnostic
from n12_agent.backends import build_model
from n12_agent.telemetry import JetsonTelemetry


def main():
    model, name = build_model("local", local_port=18080)
    path = Path("outputs") / f"agent-cache-{time.time_ns()}.jsonl"
    print(path)
    with path.open("x") as log:
        for mode in ["off", "within", "prefix", "prefix"]:
            record = run_diagnostic("Check the current GPU load and power.", model, name,
                                    JetsonTelemetry(), profile="prompt", max_retries=0,
                                    backend="local", cache_mode=mode)
            print(record.model_dump_json(), file=log, flush=True)
            print(mode, record.outcome, record.cache_turns, record.tool_calls, record.failure, flush=True)
            if not record.cache_turns or record.cached_tokens is None:
                raise RuntimeError("No cache usage reported")
            if mode == "off" and record.cached_tokens:
                raise RuntimeError("Cache OFF produced hits")
            if mode == "within" and (record.cache_turns[0]["cached"] or not record.cached_tokens):
                raise RuntimeError("Expected only per-task reuse")
            if mode == "prefix" and not record.cache_turns[0]["cached"]:
                raise RuntimeError("Missing first-turn prefix hit")
            if not any(o.tool == "get_gpu_and_power" and o.ok for o in record.observations):
                raise RuntimeError("No fresh GPU probe")


if __name__ == "__main__":
    main()
