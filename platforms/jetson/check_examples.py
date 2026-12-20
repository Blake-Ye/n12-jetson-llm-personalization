"""Paired Agent check using a fixed set of previously acquired GPU observations."""
from pathlib import Path
import json
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from n12_agent.agent import run_diagnostic
from n12_agent.backends import build_model
from n12_agent.telemetry import ReplayTelemetry
from n12_agent.plan import summary_matches


def main(source):
    model, name = build_model("local", local_port=18080)
    path = Path("outputs") / f"examples-{time.time_ns()}.jsonl"
    print(path)
    with path.open("x") as log:
        for line in source.read_text().splitlines():
            source_row = json.loads(line)
            obs = source_row["observations"][0]
            assert obs["tool"] == "get_gpu_and_power" and obs["ok"]
            gpu = obs["data"]
            for profile in ("prompt", "grounded"):
                result = run_diagnostic(source_row["question"], model, name,
                    ReplayTelemetry(snapshot={"get_gpu_and_power": gpu}),
                    profile=profile, max_retries=0, backend="local", cache_mode="off")
                observations = [o.model_dump() for o in result.observations]
                diag = result.diagnosis
                valid = bool(diag and len(observations)==1 and observations[0]["data"]==gpu
                             and summary_matches({"source":"rule"}, diag.summary, observations))
                expected = "high_load" if gpu["gpu_load_percent"] >= 80 else "healthy"
                print(profile, gpu["gpu_load_percent"], valid, diag, flush=True)
                print(json.dumps(dict(run=result.model_dump(mode="json"), expected=expected,
                                      valid_summary=valid, source_id=source_row["run_id"])), file=log, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
