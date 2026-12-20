"""Reader-facing views from the audited Jetson runs. No additional inference."""
from statistics import mean

METHODS = {
    "Minimal": "Base", "Neither": "Prompt", "E0": "Standard LoRA",
    "E3": "Branch LoRA", "E4": "Balanced LoRA",
}
TYPES = ("no_tool", "single", "parallel", "conditional")


def describe(key):
    size, method, precision = key.split()
    return size, METHODS[method], precision[1:] + "-bit"


def by_task(runs):
    """Summarize all turns per request, including failed requests."""
    for key, (_, rows, _) in runs.items():
        size, method, precision = describe(key)
        for kind in TYPES:
            group = [r for r in rows if r["query_type"] == kind]
            if len(group) != 100:
                raise ValueError(f"{key} has {len(group)} {kind} cases, expected 100")
            timing = {
                name: mean(sum(t["timings"][name] for t in r["server_turns"]) for r in group)
                for name in ("prompt_n", "prompt_ms", "predicted_ms")
            }
            yield dict(model=key, size=size, method=method, precision=precision,
                       query_type=kind, n=len(group), passed=sum(r["e2e_strict_ok"] for r in group),
                       turns=mean(r["num_llm_turns"] for r in group),
                       calls=mean(r["num_tool_calls"] for r in group),
                       prefill_tokens=timing["prompt_n"], prefill_ms=timing["prompt_ms"],
                       output_tokens=mean(r["total_output_tokens"] for r in group),
                       decode_ms=timing["predicted_ms"], wall_ms=mean(r["wall_ms"] for r in group),
                       joules=mean(r["board_j"] for r in group))


def matched_precision(runs):
    """Post-hoc subset. Condition on identical text and observations, never on pass."""
    for key, (_, low, _) in runs.items():
        if not key.endswith(" Q4"):
            continue
        other = key[:-1] + "8"
        if other not in runs:
            continue
        high = runs[other][1]
        if [r["case_id"] for r in low] != [r["case_id"] for r in high]:
            raise ValueError(f"Unpaired cases for {key} and {other}")
        pairs = [(a, b) for a, b in zip(low, high)
                 if (a["turn_outputs"], a["observations"]) == (b["turn_outputs"], b["observations"])]
        if not pairs:
            raise ValueError(f"No identical trajectories for {key} and {other}")
        size, method, _ = describe(key)
        row = dict(size=size, method=method, total=len(low), matched=len(pairs))
        for bits, group in zip((4, 8), zip(*pairs)):
            row[f"joules_{bits}bit"] = mean(r["board_j"] for r in group)
            row[f"decode_ms_{bits}bit"] = mean(
                sum(t["timings"]["predicted_ms"] for t in r["server_turns"]) for r in group)
        row["increase_pct"] = 100 * (row["joules_8bit"] / row["joules_4bit"] - 1)
        yield row


def overview(runs, general):
    confirmed = {r["model"]: r for r in general
                 if r["dataset"] == "e4-confirmation" and r["platform"] == "Jetson"}
    out = [
        "# N12 · Jetson 部署结果",
        "",
        "主测试每组 400 题，板端真实推理，工具返回冻结快照。能耗包含失败请求。"
        "最后一列来自另一组 200 道条件题，横线表示该配置未参加这组确认测试。",
        "",
        "|模型|方法|权重|通过 /400|秒/题|J/题|J/成功|条件通过 /200|",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    def order(key):
        size, method, precision = key.split()
        return float(size[:-1]), list(METHODS).index(method), precision

    for key in sorted(runs, key=order):
        size, method, precision = describe(key)
        score = runs[key][0]
        n = confirmed.get(key, {}).get("strict_count", "—")
        out.append(f"|{size}|{method}|{precision}|{score['strict_count']}|"
                   f"{score['seconds_per_query']:.2f}|{score['j_per_query']:.2f}|"
                   f"{score['j_per_success']:.2f}|{n}|")
    out += [
        "",
        "## 400 题主测试的精度覆盖",
        "",
        "每一格列出有完整逐题记录的权重位宽。工作站记录、试跑和确认集不计入。",
        "",
        "|尺寸|" + "|".join(METHODS.values()) + "|",
        "|---|" + "---:|" * len(METHODS),
    ]
    for size in sorted({k.split()[0] for k in runs}, key=lambda s: float(s[:-1])):
        cells = []
        for method in METHODS:
            bits = [f"{b}-bit" for b in (4, 8) if f"{size} {method} Q{b}" in runs]
            cells.append(" / ".join(bits) or "—")
        out.append(f"|{size}|" + "|".join(cells) + "|")
    out += [
        "",
        "[补测优先级与公平比较](../../docs/precision.md)",
        "",
        "Base 是短指令，Prompt 增加规则和示例。Standard LoRA 加权学习关键字段，"
        "Branch LoRA 加入成对条件决策，Balanced LoRA 进一步均衡句式并规范摘要。",
        "",
        "[报告](../../report/N12.pdf) · [回本计算](../../docs/n12-energy.html) · "
        "[完整总表](README.md) · [原始日志索引](metrics.csv)",
        "",
        "[按题型拆分](by_task.csv) · [相同轨迹量化对照](matched_precision.csv) · "
        "[条件确认](generalization.csv) · [现场故障](live.csv) · [缓存](cache.csv)",
        "",
        "由 `./n12 report` 自动生成。工作站训练耗电和 Jetson 推理耗电的测量范围不同。",
    ]
    return "\n".join(out) + "\n"
