"""Generate paired N12 paper-prompt results after running ./n12 audit ID."""

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from compare_staged import extra_refusal
from paper_prompts import ARRAY, EXAMPLES, NATIVE, TEXT
from plan import DEFAULTS, expected_batches, signatures, compare as score_batches


def interval(a, b):
    groups = defaultdict(list)
    for x, y in zip(a, b, strict=True):
        assert all(
            x[k] == y[k] for k in ("case_id", "group_id", "query_type", "gold_status")
        )
        groups[x["group_id"]].append(int(y["plan_ok"]) - int(x["plan_ok"]))
    assert len(groups) == 52 and len(a) == 400
    totals = [(sum(g), len(g)) for g in groups.values()]
    rng = random.Random(42)
    changes = []
    for _ in range(10000):
        correct, total = zip(*rng.choices(totals, k=len(totals)))
        changes.append(100 * sum(correct) / sum(total))
    changes.sort()
    return f"{changes[249]:+.1f} … {changes[9749]:+.1f}"


def example_mismatch(case, row):
    # A match to an example value is not proof that the model copied it.
    wanted = {
        n: {**DEFAULTS.get(n, {}), **args}
        for batch in expected_batches(case)
        for n, args in batch
    }
    return any(
        n in wanted
        and any(
            args.get(k) == v and wanted[n].get(k) != v
            for k, v in EXAMPLES.get(n, {}).items()
        )
        for batch in row["turn_batches"]
        for n, args in batch
    )


def compare(root, size, reference):
    cases = list(
        map(
            json.loads,
            (Path(__file__).parent / "data/v6/test.jsonl").read_text().splitlines(),
        )
    )
    original = root.parent / reference
    baseline = None
    print("##", "Qwen3-1.7B" if size == "small" else "Qwen3-4B")
    print(
        "\n|方法|计划 %|计划差 95% 区间 pp|单/并/条件/无|严格 /400|需工具 /300|补认拒绝后 /400|格式失败¹|示例值冲突²|执行匹配³ /300|首轮正确⁴ /300|预算超限|J/题|"
    )
    print("|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for folder, names in [
        (original, ("base", "prompt")),
        (root.parent / "n12-v6-stageNPPpNaPI" / size, ("staged",)),
        (root / size, NATIVE),
        (root / ("text_" + size), TEXT + ARRAY),
    ]:
        logs = folder / "logs"
        if not (logs / "eval_summary.json").exists():
            raise FileNotFoundError(logs)
        report = json.loads((logs / "eval_summary.json").read_text())
        for name in names:
            p = report["profiles"][name]
            rows = list(
                map(
                    json.loads,
                    (logs / f"eval_predictions_{name}.jsonl").read_text().splitlines(),
                )
            )
            if baseline is None:
                baseline, old = rows, report
            assert report["dataset_sha256"] == old["dataset_sha256"]
            assert report["gpu_name"] == old["gpu_name"]
            assert all(
                report["config"][k] == v
                for k, v in old["config"].items()
                if k != "profiles"
            )
            assert all(
                c["case_id"] == r["case_id"] for c, r in zip(cases, rows, strict=True)
            )
            by_kind = "/".join(
                str(sum(r["plan_ok"] for r in rows if r["query_type"] == kind))
                for kind in ("single", "parallel", "conditional", "no_tool")
            )
            passed = sum(r["e2e_strict_ok"] for r in rows)
            telemetry = sum(r["e2e_strict_ok"] for r in rows if r["tool_needed"])
            mismatch = sum(example_mismatch(c, r) for c, r in zip(cases, rows))
            first = sum(
                signatures([r["turn1_calls"]]) == signatures(expected_batches(c)[:1])
                for c, r in zip(cases, rows)
                if r["tool_needed"]
            )
            executed = sum(
                score_batches(c, r["turn_batches"])["plan_ok"]
                and not r["budget_exhausted"]
                for c, r in zip(cases, rows)
                if r["tool_needed"]
            )
            ci = interval(baseline, rows) if name != "base" else "—"
            print(
                f"|{name}|{100 * p['overall']['plan_accuracy']:.2f}|{ci}|{by_kind}|{passed}|{telemetry}|"
                f"{passed + sum(map(extra_refusal, rows))}|{sum(r['malformed_call'] for r in rows)}|"
                f"{mismatch}|{executed}|{first}|{sum(r['budget_exhausted'] for r in rows)}|{p['energy']['energy_j'] / 400:.2f}|"
            )
    print()


if __name__ == "__main__":
    root = Path(sys.argv[1])
    compare(root, "small", "n12-v6-5dt9VGV0")
    compare(root, "large", "n12-v6-4b-8gFQKlVV")
