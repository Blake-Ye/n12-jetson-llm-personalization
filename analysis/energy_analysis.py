"""Reader-facing views from the audited Jetson runs. No additional inference."""
import json
from statistics import mean

# Preserve the original log keys and translate them only when displaying results.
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


# Restrict this comparison to matched traces. It is a subset of the full precision results.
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
        "# N12 · Jetson results",
        "",
        "Each configuration ran 400 cases on Jetson with fixed tool responses. Energy includes failed requests. "
        "The last column covers a separate set of 200 conditional cases. A dash indicates an untested configuration.",
        "",
        "|Model|Method|Weights|Passes /400|s/query|J/query|J/success|Conditional passes /200|",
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
        "## Weight precision in the main test",
        "",
        "Each cell lists precisions with complete logs for all 400 cases. Workstation runs, pilots and confirmation runs are excluded.",
        "",
        "|Size|" + "|".join(METHODS.values()) + "|",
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
        "[4-bit results and payback](4bit.md) · [Measurement protocol](../../docs/precision.md)",
        "",
        "Base uses a short instruction. Prompt adds rules and examples. Standard LoRA gives key fields more weight. "
        "Branch LoRA adds paired conditional decisions. Balanced LoRA also balances wording and standardizes summaries.",
        "",
        "[Paper](../../report/paper/N12_paper.pdf) · [Payback calculator](../../docs/n12-energy.html) · "
        "[All results](README.md) · [Raw log index](precision.csv)",
        "",
        "[Task breakdown](precision_tasks.csv) · [4-bit vs 8-bit](8bit.md) · "
        "[Conditional pairs](precision_condition.csv) · [Live trials](live.csv) · [Cache](cache.csv)",
        "",
        "Generated by `./n12 report`. Training energy covers the workstation GPU; inference energy covers the entire Jetson board.",
    ]
    return "\n".join(out) + "\n"


def calculator(page, runs, training_j):
    """Refresh the offline calculator from the same source as the result tables."""
    before, marker, rest = page.partition("const data=")
    _, end, after = rest.partition(";\n")
    if not marker or not end:
        raise ValueError("Missing embedded data in the energy calculator")
    data = []
    for key, (score, _, _) in runs.items():
        size, method, bits = describe(key)
        if method == "Base":
            continue
        energy = 0 if method == "Prompt" else training_j[key.rsplit(" ", 1)[0]]
        data.append(dict(size=size, name=f"{size} · {method} · {bits}", t=energy,
                         e=score['j_per_query'], k=score['strict_count'], p=score['j_per_success']))
    return before + marker + json.dumps(data, ensure_ascii=False) + end + after


def four_bit(runs, general, training_j, pairs, conditional_pairs):
    """Same-width deployment results, with a focused paired analysis of the two controls."""
    from weighted_report import payback

    labels = [f"{size} {method} Q4" for size in ("0.6B", "1.7B", "4B") for method in METHODS]
    confirmed = {r["model"]: r for r in general
                 if r["dataset"] == "e4-confirmation" and r["platform"] == "Jetson"}
    out = [
        "# Jetson · 4-bit 对照",
        "",
        "三个尺寸共 15 组，统一使用 Q4_K_M、15 W 模式和单请求前缀缓存。"
        "每组在 Jetson 上推理，工具读取相同的冻结快照。点击方法名可以查看原始数据。",
        "",
        "## 主测试",
        "",
        "每组 400 题，四类各 100 题。严格通过要求调用计划和最终诊断均合格。"
        "时间和 VDD_IN 整板能耗覆盖全部轮次和失败请求，排除模型加载、预热及题间冷却。",
        "",
        "|尺寸|方法|严格通过|成功率|工具 Sample-F1|计划正确率|诊断 Macro-F1|秒/题|平均 W|J/题|J/成功|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key in labels:
        r = runs[key][0]
        size, method, _ = describe(key)
        out.append(f"|{size}|[{method}](../../{r['summary']})|{r['strict_count']}/400|"
                   f"{r['strict_fraction']:.2%}|{r['sample_f1']:.2%}|{r['plan']:.2%}|"
                   f"{r['diagnosis_macro_f1']:.2%}|{r['seconds_per_query']:.2f}|"
                   f"{r['mean_w']:.2f}|{r['j_per_query']:.2f}|{r['j_per_success']:.2f}|")
    out += [
        "",
        "## 条件确认集",
        "",
        "每个请求配一条应停止和一条应继续的观测，两题都严格通过才记一对成功。"
        "此处只列参加同一份确认集的配置。题集已用于分析，本次追加对照不作为新盲测。",
        "",
        "|尺寸|方法|计划正确 /200|通过 /200|成对通过 /100|应停通过 /100|应继续通过 /100|秒/题|平均 W|J/题|J/成功|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key in labels:
        if key not in confirmed:
            continue
        r = confirmed[key]
        size, method, _ = describe(key)
        out.append(f"|{size}|[{method}](../../{r['source']})|{r['plan_count']}|{r['strict_count']}|"
                   f"{r['pair_strict_count']}|{r['stop_pass']}|{r['continue_pass']}|"
                   f"{r['seconds_per_query']:.2f}|{r['mean_w']:.2f}|{r['j_per_query']:.2f}|"
                   f"{r['j_per_success']:.2f}|")
    out += [
        "",
        "## 0.6B 追加对照",
        "",
        "差值为前者减后者。成功率差以百分点计，能耗差为负表示前者省电。"
        "方括号给出 95% 配对区间，主测试按 52 个场景组、确认集按 100 对请求各重采样 10,000 次。"
        "区间只反映题目构成变化。",
        "",
        "|题集|比较|新增 / 丢失|成功率差|秒/题差|J/题差|J/成功差|",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for name, comparisons in (("主测试", pairs), ("确认集", conditional_pairs)):
        for p in comparisons:
            a, b = p['left'], p['right']
            if a not in ('0.6B E3 Q4', '0.6B E4 Q4') or b not in ('0.6B E0 Q4', '0.6B E3 Q4'):
                continue
            cells = [f"{p[k]:+.2f} [{p[k+'_low']:+.2f}, {p[k+'_high']:+.2f}]"
                     for k in ('strict_pp', 'seconds_per_query', 'j_per_query', 'j_per_success')]
            out.append(f"|{name}|{describe(a)[1]} − {describe(b)[1]}|{p['wins']} / {p['losses']}|"
                       + "|".join(cells) + "|")
    out += [
        "",
        "## 0.6B 各诊断状态的召回率",
        "",
        "每格为该状态判对数 / 该状态真实题数。这里只核对最终状态，"
        "整题严格通过还要求工具调用、证据和摘要等同时正确。",
        "",
        "|主测试状态|Standard LoRA|Branch LoRA|Balanced LoRA|",
        "|---|---:|---:|---:|",
    ]
    variants = [runs[f"0.6B {m} Q4"][1] for m in ('E0', 'E3', 'E4')]
    for status in sorted({r['gold_status'] for r in variants[0]}):
        cells = []
        for rows in variants:
            group = [r for r in rows if r['gold_status'] == status]
            cells.append(f"{sum(r['pred_status']==status for r in group)}/{len(group)}")
        out.append(f"|`{status}`|" + "|".join(cells) + "|")
    missed = [r for r in variants[-1] if r['gold_status']=='memory_growth' and r['pred_status']=='healthy']
    out += [
        "",
        f"Balanced LoRA 将 {len(missed)} 道内存增长题判为健康，"
        f"其中 {sum(r['plan_ok'] for r in missed)} 道工具计划完全正确。"
        "可在[逐题记录](../../" + runs['0.6B E4 Q4'][0]['predictions'] +
        ")中搜索 `test-1-7-fault` 查看实例。",
        "",
        "## 0.6B 训练回本估算",
        "",
        "按主测试均值，用一次 Frigg GPU 训练耗电除以 Jetson 每题或每成功任务节省的焦耳数，向上取整。"
        "两种分母回答不同问题。假设后续题目分布不变，未计入模型导出、传输和试错训练。",
        "",
        "|方法|训练 Wh|对同尺寸 Prompt · 请求数|对同尺寸 Prompt · 成功数|对 4B Prompt · 请求数|对 4B Prompt · 成功数|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m in ('E0', 'E3', 'E4'):
        key = f"0.6B {m} Q4"
        joules = training_j[f"0.6B {m}"]
        costs = [payback(joules, runs[f"{size} Neither Q4"][0][metric], runs[key][0][metric])
                 for size in ('0.6B', '4B') for metric in ('j_per_query', 'j_per_success')]
        out.append(f"|{METHODS[m]}|{joules/3600:.2f}|" + "|".join(costs) + "|")
    out += ["", "[按题型耗时与 token](by_task.csv) · [失败分类](errors.csv) · [板端监测](thermal.csv) · "
            "[训练记录](training.csv) · [主测试配对](paired.csv) · [条件配对](conditional_paired.csv) · "
            "[复现说明](../../docs/precision.md)"]
    return "\n".join(out) + "\n"
