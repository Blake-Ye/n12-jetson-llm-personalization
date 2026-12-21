"""Paired comparison of audited N12 v6 runs. Pass the staged results directory."""

import json
import sys
import re
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "platforms/workstation" / "train_scripts"))
from eval_sft import _strip_special_tokens


def extra_refusal(row):
    """Secondary sensitivity only. Keep every other strict check and word limit."""
    if row["tool_needed"] or row["summary_ok"] or not all(
        row[key] for key in ("plan_ok", "strict_json_ok", "status_ok", "action_ok", "evidence_ok")
    ):
        return False
    summary = json.loads(_strip_special_tokens(row["final_raw_output"]))["summary"]
    return len(summary.split()) <= 25 and bool(
        re.search(r"\b(unsupported|refused)\b", summary, re.I)
    )


def load(folder, name):
    logs = folder / "logs"
    summary = json.loads((logs / "eval_summary.json").read_text())
    path = logs / f"eval_predictions_{name}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == summary["test_cases"] == 400
    profile = summary["profiles"][name]
    metrics = profile["overall"]
    print(name, {k: metrics[k] for k in (
        "plan_accuracy", "diagnosis_macro_f1", "e2e_strict_accuracy",
        "avg_llm_turns", "avg_input_tokens", "avg_output_tokens", "avg_latency_ms")})
    print("J/query, J/success", round(profile["energy"]["energy_j"]/len(rows), 2),
          profile["joules_per_strict_success"])
    print("strict, additional refusal matches, strict on telemetry only",
          sum(r["e2e_strict_ok"] for r in rows), sum(map(extra_refusal, rows)),
          sum(r["e2e_strict_ok"] for r in rows if r["tool_needed"]))
    return summary, rows


def compare(run, size, original):
    print(size)
    previous = run.parent / original
    load(previous, "base")
    if size == "small":
        load(previous, "lora")
    old, a = load(previous, "prompt")
    new, b = load(run / size, "staged")
    for k in ("dataset_sha256", "gpu_name"):
        assert old[k] == new[k]
    for k, value in old["config"].items():
        if k != "profiles":
            assert new["config"][k] == value
    assert not new["config"]["no_system_prompt"]
    pairs = list(zip(a, b, strict=True))
    for x, y in pairs:
        assert all(x[k] == y[k] for k in ("case_id", "group_id", "query_type", "gold_status"))
    for kind in ("single", "parallel", "conditional", "no_tool"):
        sub = [(x, y) for x, y in pairs if y["query_type"] == kind]
        assert len(sub) == 100
        print(kind, "v2/staged", {
            k: [sum(pair[i][k] for pair in sub) for i in (0,1)]
            for k in ("plan_ok","e2e_strict_ok")})
    # Compare final answers on cases where both planners retrieved the same correct evidence.
    same = [(x, y) for x, y in pairs if y["tool_needed"] and x["plan_ok"]
            and y["plan_ok"] and x["observations"] == y["observations"]]
    print("Matched correct plans and observations", len(same),
          "strict v2/staged", [sum(pair[i]["e2e_strict_ok"] for pair in same) for i in (0,1)])
    # A handoff requires one call-bearing generation per batch, a stop, then diagnosis.
    stops = [_strip_special_tokens(y["turn_outputs"][-2]) for y in b
             if y["num_llm_turns"] == len(y["turn_batches"]) + 2]
    print("Handoffs, literal [], >100 chars, mean stop chars",
          len(stops), stops.count("[]"), sum(len(s)>100 for s in stops),
          round(mean(map(len,stops)),1) if stops else None)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    compare(root, "small", "n12-v6-5dt9VGV0")
    compare(root, "large", "n12-v6-4b-8gFQKlVV")
