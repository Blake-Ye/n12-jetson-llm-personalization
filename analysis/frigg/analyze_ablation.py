"""Paired v6 validation ablations. Run after audit.py on both folders."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import random
import sys

from audit import lines, read, ablation
from main_metrics import sample_f1


def interval(rows, delta):
    # Keep related validation cases together when resampling paired changes in percentage points.
    grouped = defaultdict(list)
    for row, d in zip(rows, delta, strict=True):
        grouped[row["group_id"]].append(d)
    units = [(sum(g), len(g)) for g in grouped.values()]
    rng = random.Random(42)
    changes = []
    for _ in range(10000):
        a, b = zip(*rng.choices(units, k=len(units)))
        changes.append(100 * sum(a) / sum(b))
    changes.sort()
    return f"{100 * mean(delta):+.1f} [{changes[249]:+.1f}, {changes[9749]:+.1f}]"


def analyze(folder):
    logs = folder / "logs"
    report = read(logs / "eval_summary.json")
    assert (
        report["config"]["split"] == "val" and report["config"]["eval_batch_size"] == 16
    )
    groups = {
        k: lines(logs / f"eval_predictions_{k}.jsonl") for k in ablation.prompts()
    }
    full = groups["full"]
    assert len(full) == 200 and len({r["group_id"] for r in full}) == 49
    assert Counter(r["query_type"] for r in full) == dict(
        single=50, parallel=50, conditional=50, no_tool=50
    )
    print("##", "1.7B" if folder.name == "small" else "4B")
    print(
        "\n|提示|选择 F1|计划|相对 full 计划差 pp [95%]|单/并/条件/无|首轮多调|多查/漏查|超预算|严格成功|严格成功（需工具）|诊断 F1|秒/题|J/题|J/成功|"
    )
    print("|---|" + "---:|" * 13)
    for name, rows in groups.items():
        profile = report["profiles"][name]
        scores = profile["overall"]
        assert all(
            (x["case_id"], x["group_id"]) == (y["case_id"], y["group_id"])
            for x, y in zip(full, rows, strict=True)
        )
        by_type = "/".join(
            str(sum(r["plan_ok"] for r in rows if r["query_type"] == t))
            for t in ("single", "parallel", "conditional", "no_tool")
        )
        early = sum(
            len(r["turn1_calls"]) > 1 for r in rows if r["query_type"] == "conditional"
        )
        over = sum(bool(r["extra_tools"]) for r in rows)
        under = sum(bool(r["missing_tools"]) for r in rows)
        budget = sum(r["budget_exhausted"] for r in rows)
        d = [x["plan_ok"] - y["plan_ok"] for x, y in zip(rows, full)]
        ci = interval(rows, d) if name != "full" else "—"
        success = sum(r["e2e_strict_ok"] for r in rows)
        telemetry = sum(r["e2e_strict_ok"] for r in rows if r["tool_needed"])
        energy = profile["energy"]["energy_j"]
        f1 = scores["diagnosis_macro_f1"]
        cost = f"{energy / success:.1f}" if success else "—"
        result = "—|—|—" if name == "zero" else f"{success}|{telemetry}|{f1:.2%}"
        print(
            f"|[{name}]({folder.name}/logs/input_{name}.txt)|{mean(map(sample_f1, rows)):.2%}|"
            f"{scores['plan_accuracy']:.2%}|{ci}|{by_type}|{early}|{over}/{under}|{budget}|"
            f"{result}|{scores['avg_latency_ms'] / 1000:.2f}|{energy / len(rows):.1f}|{cost}|"
        )
    print()
    changed = [
        (x, y)
        for x, y in zip(full, groups["no_parallel"], strict=True)
        if x["query_type"] == "conditional"
        and len(x["turn1_calls"]) > 1
        and len(y["turn1_calls"]) <= 1
    ]
    print(
        f"- 删并行规则后，原先首轮多调的条件题有 {len(changed)} 道不再多调，"
        f"其中 {sum(y['plan_ok'] for x, y in changed)} 道完整计划正确。"
        f"变动涉及 {len({x['group_id'] for x, y in changed})} 个场景组。"
    )
    for name in ("full", "no_parallel", "no_conditional", "neither"):
        cond = [x for x in groups[name] if x["query_type"] == "conditional"]
        print(
            f"- {name} 条件题首轮精确匹配 {sum(x['t1_exact_call_ok'] for x in cond)}，"
            f"首轮正确但完整计划错误 {sum(x['t1_exact_call_ok'] and not x['plan_ok'] for x in cond)}。"
        )
    for label, test in [
        ("条件计划", lambda x: x["plan_ok"]),
        ("条件首轮多调", lambda x: len(x["turn1_calls"]) > 1),
    ]:
        sub = [r for r in full if r["query_type"] == "conditional"]
        # Does the effect of the parallel rule change when the conditional rule is present?
        diff = [
            test(a) - test(b) - test(c) + test(d)
            for a, b, c, d in zip(
                *(
                    groups[k]
                    for k in ("full", "no_parallel", "no_conditional", "neither")
                ),
                strict=True,
            )
            if a["query_type"] == "conditional"
        ]
        print(
            f"- {label}的交互项为 {interval(sub, diff)} pp，覆盖 {len(set(r['group_id'] for r in sub))} 个场景组。"
        )
    print()


if __name__ == "__main__":
    print("# 逐项消融 · v6 验证集\n")
    print(
        "点击方法名查看首题实际输入。单/并/条件/无每类 50 题，首轮多调只看条件题。多查和漏查按工具名称集合逐题统计，两列可重叠。严格成功按 200 题计，需工具按 150 题计。Zero 不评价诊断。交互项为 full − no_parallel − no_conditional + neither。按场景组配对重采样 10,000 次，区间未做多重比较校正。\n"
    )
    for size in ("small", "large"):
        analyze(Path(sys.argv[1]) / size)
