"""Paired cache check through the deployed PydanticAI CLI's run_diagnostic path."""
from replay import ROOT, measured, power_reader
from n12_agent.agent import run_diagnostic
from n12_agent.backends import build_model
from n12_agent.telemetry import ReplayTelemetry
import json
import time


def main():
    model, name = build_model("local", local_port=18080)
    read = power_reader()
    cases = list(map(json.loads, (ROOT/"data/v6/val.jsonl").read_text().splitlines()))
    out = ROOT / "outputs" / f"agent-pilot-{time.time_ns()}.jsonl"
    print(out, flush=True)

    def call(i, mode):
        row = cases[i]
        env = ReplayTelemetry(row["scenario"], row["telemetry_snapshot"])
        record = run_diagnostic(row["messages"][1]["content"], model, name, env,
                                profile="prompt", case_id=row["case_id"], max_retries=0,
                                backend="local", cache_mode=mode)
        return dict(case_id=record.case_id, mode=mode, calls=record.tool_calls,
                    turns=record.cache_turns, logical=record.prompt_tokens,
                    cached=record.cached_tokens, prefill=record.prefill_tokens,
                    output=record.completion_tokens, outcome=record.outcome,
                    events=record.events[1:], failure=record.failure)

    order = ["off", "within", "prefix"]
    with out.open("x") as f:
        for rep in range(3):
            for mode in order[rep:] + order[:rep]:
                call(4, "off")
                for i in (2, 5, 6, 14):
                    row = measured(read, lambda: call(i, mode))
                    print(json.dumps(dict(row, rep=rep)), file=f, flush=True)
                    print(rep, mode, i, row["outcome"], row["turns"], flush=True)
                    assert row["turns"] and row["logical"] == row["cached"] + row["prefill"]
                    if mode == "off":
                        assert not row["cached"]
                    if mode == "within":
                        assert not row["turns"][0]["cached"]


if __name__ == "__main__":
    main()
