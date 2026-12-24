"""Audit closed-loop Orin predictions and compute both energy break-even counts."""
import hashlib
import math
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
FT = ROOT / "platforms/workstation"
DATA = ROOT / "platforms/data_generation/data"
sys.path[:0] = [str(ROOT / "analysis/frigg"), str(FT / "train_scripts"), str(ROOT / "platforms/jetson/runtime")]
from weighted_metrics import RUNS, read, lines, sample_f1
from main_metrics import REPORTS, report_link
from eval_sft import _case_steps, _aggregate

BOARD = ROOT / "results/orin-weighted-v6"
PROFILES = {"base": "Base", "neither": "Prompt", "lora": "LoRA"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# Round up to the first whole task that covers training energy. No saving means no break-even.
def payback(training, reference, new):
    if reference is None or new is None:
        return "无定义"
    if reference <= new:
        return "不回本"
    return f"{math.ceil(training / (reference - new)):,}"


def audit_row(case, idx, prompt, row):
    # Replay saved replies through the same tool executor and scorer used during inference.
    steps = _case_steps(case, idx, prompt, max_tool_calls=6, max_retries=0)
    next(steps)
    for i, output in enumerate(row["turn_outputs"], 1):
        try:
            steps.send((output, 0, 0, 0))
        except StopIteration as done:
            assert i == len(row["turn_outputs"]) == len(row["server_turns"])
            for key in ("case_id", "query_type", "observations", "gold_status", "pred_status",
                        "plan_ok", "e2e_strict_ok", "expected_all_tools"):
                assert done.value[key] == row[key], (idx, key)
            break
    else:
        raise ValueError(f"Incomplete case {idx}")
    samples = row["power_samples_s_w"]
    assert len(samples) >= 2 and all(w > 0 for t, w in samples)
    assert all(b[0] > a[0] for a, b in zip(samples, samples[1:]))
    # Integrate VDD_IN watts over the measured intervals in seconds to recover board joules.
    energy = sum((b-a)*(x+y)/2 for (a,x),(b,y) in zip(samples, samples[1:]))
    assert math.isclose(energy, row["board_j"])
    assert math.isclose(1000*(samples[-1][0]-samples[0][0]), row["wall_ms"])


def measure(size, profile, cases, hashes, data_sha):
    folder = BOARD / f"{size}-{profile}"
    meta = read(folder/"metadata.json")
    assert meta["split"] == "test" and meta["data_sha256"] == data_sha
    assert meta["profile"] == profile and meta["rail"] == "VDD_IN"
    assert meta["cache"] and meta["warm_val"] and not meta["per_type"]
    kind = "lora" if profile == "lora" else ("base" if size == "4B" else "tied")
    model = f"Qwen3-{size}-{kind}-Q4_K_M.gguf"
    assert Path(meta["model"]).name == model and hashes[model] == meta["model_sha256"]
    system = FT/"prompts"/("neither.md" if profile == "neither" else "base.md")
    assert digest(system) == meta["system_sha256"]
    prompt = system.read_text()
    rows = lines(folder/"predictions.jsonl")
    assert len(rows) == len(cases) == 400
    for i, (case, row) in enumerate(zip(cases, rows, strict=True)):
        audit_row(case, i, prompt, row)
    workstation = ROOT/"results"/RUNS[size]/"logs"
    key = "prompt" if profile == "neither" else profile
    assert rows[0]["server_turns"][0]["prompt_sha256"] == digest(workstation/f"input_{key}.txt")
    hits = sum(r["server_turns"][0]["timings"]["cache_n"] > 0 for r in rows)
    assert hits > 0
    energy = sum(r["board_j"] for r in rows)
    good = sum(r["e2e_strict_ok"] for r in rows)
    per = energy/400
    # Failed attempts still consume energy. Only strict successes count in the denominator.
    unit = energy/good if good else None
    summary = read(folder/"summary.json")
    assert math.isclose(summary["board_j_per_query"], per)
    assert summary["strict_success"] == good/400
    assert summary["board_j_per_success"] == unit
    latencies = sorted(r["wall_ms"]/1000 for r in rows)
    plan = mean(r["plan_ok"] for r in rows)
    conditional = mean(r["plan_ok"] for r in rows if r["query_type"] == "conditional")
    score = _aggregate(rows)["diagnosis_macro_f1"]
    value = f"{unit:.2f}" if unit is not None else "—"
    path = report_link(folder)
    line = (f"|{size}|[{PROFILES[profile]}]({path}/summary.json)|{mean(map(sample_f1, rows)):.2%}|"
            f"{plan:.2%}|{conditional:.2%}|{score:.2%}|{good/400:.2%} ({good})|"
            f"{mean(latencies):.3f}|{latencies[379]:.3f}|{energy/sum(latencies):.2f}|"
            f"{per:.2f}|{value}|{hits}/400|")
    return line, (per, unit)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable audit checks")
    data = DATA/"v6/test.jsonl"
    data_sha = digest(data)
    assert data_sha == read(data.parent/"manifest.json")["sha256"]["test"]
    cases = lines(data)
    assert len({c["case_id"] for c in cases}) == 400
    hashes = {name: sha for sha, name in (s.split() for s in (BOARD/"models.sha256").read_text().splitlines())}
    assert len(hashes) == 6
    platform = (BOARD/"platform.txt").read_text()
    for name in ("eval_sft", "plan", "data_prep", "ablation"):
        assert digest(FT/f"train_scripts/{name}.py") in platform
    table, same, cross = [], [], []
    tasks, changes = [], []
    previous = None
    costs = {}
    for size in RUNS:
        for profile in PROFILES:
            line, costs[size, profile] = measure(size, profile, cases, hashes, data_sha)
            table.append(line)
        rows = lines(BOARD/f"{size}-lora/predictions.jsonl")
        passed = {r["case_id"] for r in rows if r["e2e_strict_ok"]}
        counts = [sum(r["e2e_strict_ok"] for r in rows if r["query_type"] == k)
                  for k in ("no_tool","single","parallel","conditional")]
        tasks.append(f"|{size}|" + "|".join(map(str,counts)) + "|")
        energy = sum(r["board_j"] for r in rows)
        secs = sum(r["wall_ms"] for r in rows)/1000
        if previous:
            smaller, prior, joules, time = previous
            gain = len(passed)-len(prior)
            assert gain > 0
            changes.append(f"|{smaller} → {size}|{len(passed-prior)}|{len(prior-passed)}|{gain}|"
                           f"{(energy-joules)/gain:.2f}|{(secs-time)/gain:.2f}|")
        previous = size, passed, energy, secs
    for size, run in RUNS.items():
        train = read(ROOT/"results"/run/"logs/train_energy_summary.json")
        assert train["dataset_sha256"]["test"] == data_sha and train["hyperparams"]["decision_weighting"]
        training = train["energy"]["overall"]["energy_j"]
        new, success = costs[size, "lora"]
        for (ref, profile), (base, unit) in costs.items():
            if profile == "lora":
                continue
            delta = f"{unit-success:+.3f}" if unit is not None and success is not None else "—"
            line = (f"|{size}|{ref} {PROFILES[profile]}|{training/3600:.2f}|{base-new:+.3f}|"
                    f"{payback(training,base,new)}|{delta}|{payback(training,unit,success)}|")
            (same if ref == size else cross).append(line)
    header = """|LoRA|对照|训练 Wh|节省 J/请求|回本请求数|节省 J/成功|回本成功数|
|---|---|---:|---:|---:|---:|---:|"""
    report = f"""# Jetson Orin Nano 常驻推理与 LoRA 能耗回本

同一套 v6 Test 400 题，四种任务各 100 题。Q4_K_M，单槽单请求，15 W 模式。每组重启服务，用同一条验证题预热，随后保持跨请求前缀缓存。Base 和 LoRA 用短提示，Prompt 用 Neither。工具观测来自固定回放，推理和 VDD_IN 功率来自实机。

## 同规模 LoRA 回本

{header}
{chr(10).join(same)}

回本次数为 Frigg 本轮训练 GPU 总焦耳除以每次节省的板端焦耳，向上取整。训练含加载、验证和合并，未计工作站其他部件、量化及传输。每成功任务能耗用全部请求总能耗除以严格成功数，包含失败开销。按成功数比较的是固定题型比例下的预期产出，不假设失败重试能成功。节省量非正时当前均值下不回本，零成功时对应比值无定义。

## 测试结果

|规模|方法|工具 F1|计划|条件计划|诊断 Macro-F1|严格成功率|均值 s|P95 s|平均 W|J/请求|J/成功|首轮缓存命中|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(table)}

每次请求从回放开始到完成评分，含多轮交互。每约 100 ms 采样一次并做梯形积分，含请求期间的空闲基线，不含启动、预热和请求间等待。首轮缓存命中指首轮复用至少一个 token。每组一轮，能耗差接近零时回本估计对波动敏感。工作站批量生成耗时和板端单请求耗时的测量范围不同。

## 增大模型规模的收益

各列为 100 道题中严格通过的题数。

|LoRA|无需工具|单工具|并行|条件|
|---|---:|---:|---:|---:|
{chr(10).join(tasks)}

以同一批 400 次请求的能耗和耗时差除以净增加的严格成功数。下表只计算推理成本，最后两列是整批分摊值。

|LoRA 变化|错转对|对转错|净增成功|每净增一次的额外 J|每净增一次的额外秒数|
|---|---:|---:|---:|---:|---:|
{chr(10).join(changes)}

0.6B 在第 5 题后和每 25 题之间休息 20 秒，1.7B 与 4B 缩短为 5 秒。两次加载 4B 时累计压缩交换内存增量触发保护，分批重启后各组完整跑完。休息时间不计入能耗和延迟，温度及运行顺序可能影响跨规模比较。每组均保持同一服务槽，跨请求启用前缀缓存。

## 跨规模 LoRA 回本

{header}
{chr(10).join(cross)}

运行 `./n12 python analysis/weighted_report.py` 重放评分、验证功耗并生成本报告。参见[平台记录]({report_link(BOARD)}/platform.txt)和[量化权重哈希]({report_link(BOARD)}/models.sha256)。
"""
    (REPORTS/"ORIN_WEIGHTED.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
