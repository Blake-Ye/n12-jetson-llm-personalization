"""Compare two audited N12 LoRA runs at the same training budget and test protocol."""

import json
import re
import sys
from pathlib import Path


def read(p):
    return json.loads(p.read_text())


def load(run):
    logs = run / "logs"
    train = read(logs / "train_energy_summary.json")
    test = read(logs / "eval_summary.json")
    rows = [
        json.loads(s)
        for s in (logs / "eval_predictions_lora.jsonl").read_text().splitlines()
    ]
    return train, test, test["profiles"]["lora"], rows


def compare(raw, post):
    a, b = load(raw), load(post)
    for field in (
        "dataset_sha256",
        "hyperparams",
        "train_data_stats",
        "val_data_stats",
        "gpu_name",
    ):
        assert a[0][field] == b[0][field], field
    for field in ("dataset_sha256", "gpu_name", "test_cases"):
        assert a[1][field] == b[1][field], field
    for field, value in b[1]["config"].items():
        if field != "profiles":
            assert a[1]["config"][field] == value, field
    assert a[2]["system_prompt_sha256"] == b[2]["system_prompt_sha256"]
    assert not a[1]["config"]["no_system_prompt"]
    assert a[0]["protocol_model"] == b[0]["model_id"]
    assert a[0]["model_id"].endswith("/backbone")
    assert len(a[3]) == len(b[3]) == 400
    for x, y in zip(a[3], b[3], strict=True):
        assert all(
            x[k] == y[k] for k in ("case_id", "group_id", "query_type", "gold_status")
        )
    print("|指标|纯预训练 + LoRA|官方后训练 + LoRA|")
    print("|---|---:|---:|")

    def row(label, fn):
        print(f"|{label}|{fn(*a)}|{fn(*b)}|")

    for label, field in [
        ("工具计划", "plan_accuracy"),
        ("诊断 Macro-F1", "diagnosis_macro_f1"),
        ("严格整题", "e2e_strict_accuracy"),
    ]:
        row(label, lambda t, e, p, g: f"{p['overall'][field]:.2%}")
    row(
        "训练全流程 GPU Wh",
        lambda t, e, p, g: round(t["energy"]["overall"]["energy_wh"], 2),
    )
    row("推理 GPU J/题", lambda t, e, p, g: round(p["energy"]["energy_j"] / len(g), 2))

    def per_success(t, e, p, g):
        n = sum(r["e2e_strict_ok"] for r in g)
        return round(p["energy"]["energy_j"] / n, 2) if n else "—"

    row("GPU J/严格成功任务", per_success)
    # Diagnostic only. Single-tool questions have one unambiguous expected name.
    def first_name(t, e, p, g):
        hits = 0
        for r in g:
            if r["query_type"] != "single":
                continue
            match = re.search(r'"name"\s*:\s*"([^"]+)"', r["turn_outputs"][0])
            if match and [match[1]] == r["expected_tools"]:
                hits += 1
        return f"{hits}/100"

    row("单工具首个 name 命中（仅排查）", first_name)
    for label, kind in [
        ("单工具", "single"),
        ("并行", "parallel"),
        ("条件", "conditional"),
        ("无工具", "no_tool"),
    ]:

        def counts(t, e, p, g):
            subset = [r for r in g if r["query_type"] == kind]
            assert len(subset) == 100
            return f"{sum(r['plan_ok'] for r in subset)} / {sum(r['e2e_strict_ok'] for r in subset)}"

        row(label + "（计划 / 整题命中数）", counts)
    for label, key in [("工具计划", "plan_ok"), ("严格整题", "e2e_strict_ok")]:
        pairs = [(x[key], y[key]) for x, y in zip(a[3], b[3], strict=True)]
        print(
            f"\n{label}：两者均对 {pairs.count((True, True))}；仅纯预训练路线对 {pairs.count((True, False))}；"
            f"仅官方后训练路线对 {pairs.count((False, True))}；均错 {pairs.count((False, False))}。"
        )


if __name__ == "__main__":
    compare(Path(sys.argv[1]), Path(sys.argv[2]))
