"""Select separately by model, on the frozen validation split only."""
import json
from pathlib import Path
import sys

from analyze_ablation import interval
from audit import ablation, lines


def analyze(folder):
    config = json.loads((folder/"logs/eval_summary.json").read_text())["config"]
    variants = (ablation.grounding_study() if config.get("grounding_study") else
                ablation.branch_study() if config.get("branch_study") else ablation.refinement())
    records = {k: lines(folder/"logs"/f"eval_predictions_{k}.jsonl") for k in variants}
    ref = records["full"]
    assert len(ref) == 200 and sum(r["tool_needed"] for r in ref) == 150
    print("|版本|计划正确 /200|相对 v2 的计划差 pp [95%]|条件计划 /50|需工具严格成功 /150|无工具严格成功 /50|全部严格成功 /200|超预算|")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    eligible = {}
    for k,rows in records.items():
        assert [r["case_id"] for r in rows] == [r["case_id"] for r in ref]
        plan = sum(r["plan_ok"] for r in rows)
        cond = sum(r["plan_ok"] for r in rows if r["query_type"]=="conditional")
        passed = sum(r["e2e_strict_ok"] for r in rows)
        tools = sum(r["e2e_strict_ok"] for r in rows if r["tool_needed"])
        budget = sum(r["budget_exhausted"] for r in rows)
        delta = interval(ref, [r["plan_ok"]-b["plan_ok"] for r,b in zip(rows,ref)])
        print(f"|{k}|{plan}|{delta}|{cond}|{tools}|{passed-tools}|{passed}|{budget}|")
        if k == "full":
            minimum = tools, plan
        if tools >= minimum[0] and plan >= minimum[1]:
            eligible[k] = (tools, plan)
    winner = max(eligible, key=eligible.get)
    print(f"\n按预定规则选出 **{winner}**。\n")
    (folder/"selected.md").write_text(variants[winner])


if __name__ == "__main__":
    print("# Prompt 修订 · Frigg 验证集\n")
    print("对同一模型，计划正确数、需工具严格成功数均不得低于 full，再依次最大化需工具严格成功数和计划正确数。区间按场景组配对重采样，未校正多重比较，仅供探索。\n")
    for name, size in [("small", "1.7B"), ("large", "4B")]:
        print(f"## Qwen3-{size}\n")
        analyze(Path(sys.argv[1])/name)
