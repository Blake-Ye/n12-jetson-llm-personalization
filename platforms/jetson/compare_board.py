"""Compare the same validation IDs across Orin prompt variants."""
from pathlib import Path
import json
import sys


def main(root):
    ids = None
    print("# Orin 1.7B Q4_K_M · 提示词小样本复核\n")
    print("四类各取五题，开启跨题复用。每组只跑一次，未轮换，不能用来估计完整验证集收益。\n")
    print("|提示|计划 /20|条件计划 /5|需工具严格成功 /15|全部严格成功 /20|超预算|")
    print("|---|---:|---:|---:|---:|---:|")
    for name in ("prompt","neither","route_pair","grounded","grounded_short"):
        folder, = root.glob(name+"-val-*")
        meta = json.loads((folder/"metadata.json").read_text())
        assert meta["cache"] and meta["profile"] == name and meta["split"] == "val"
        rows = list(map(json.loads,(folder/"predictions.jsonl").read_text().splitlines()))
        keys = [r["case_id"] for r in rows]
        if ids is None:
            ids = keys
        assert ids == keys and len(set(keys)) == 20
        plan = sum(r["plan_ok"] for r in rows)
        cond = sum(r["plan_ok"] for r in rows if r["query_type"]=="conditional")
        needs = sum(r["e2e_strict_ok"] for r in rows if r["tool_needed"])
        total = sum(r["e2e_strict_ok"] for r in rows)
        budget = sum(r["budget_exhausted"] for r in rows)
        print(f"|{name}|{plan}|{cond}|{needs}|{total}|{budget}|")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
