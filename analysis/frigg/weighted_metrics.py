"""Rebuild the weighted LoRA comparison from audited Frigg runs."""
from statistics import mean

from audit import lines, read, main as audit
from main_metrics import REPORTS, RESULTS, ROOT, report_link, sample_f1

RUNS = {
    "0.6B": "n12-v7-06bmlHU0hrz",
    "1.7B": "n12-weighted-17b8nkWam7F",
    "4B": "n12-weighted-4bB6mqWuig",
}


def rebuild():
    table, training = [], []
    by_task, paired = [], []
    previous = None
    settings = None
    for size, run in RUNS.items():
        folder = RESULTS / run
        audit(folder, neither=True)
        logs = folder / "logs"
        train = read(logs / "train_energy_summary.json")
        report = read(logs / "eval_summary.json")
        h = train["hyperparams"]
        # Micro-batch size can vary with GPU memory, while the effective batch stays at 16.
        common = {k: v for k, v in h.items() if k not in ("batch_size", "grad_accum")}
        current = (common, report["config"], train["gpu_name"])
        if settings is None:
            settings = current
        assert current == settings, size
        assert train["train_data_stats"]["truncated_turns"] == 0
        assert train["val_data_stats"]["truncated_turns"] == 0
        assert h["effective_batch_size"] == 16 and h["decision_weighting"]
        assert report["config"]["eval_batch_size"] == 16
        scores = [v for v in train["val_epoch_metrics"] if "eval_agent_score" in v]
        assert [v["step"] for v in scores] == list(range(94, 565, 94))
        best = max(scores, key=lambda v: v["eval_agent_score"])
        assert train["best_checkpoint"].endswith(f"checkpoint-{best['step']}")
        energy = train["energy"]["overall"]
        training.append(f"|[{size}]({report_link(logs)}/train_energy_summary.json)|"
                        f"{h['batch_size']} × {h['grad_accum']}|{best['step']}|"
                        f"{best['eval_strict_success']:.2%}|{energy['duration_s']/60:.1f}|"
                        f"{energy['energy_j']/3600:.2f}|")
        for key, title in [('base', 'Minimal'), ('prompt', 'Neither'), ('lora', 'LoRA + Minimal')]:
            p = report["profiles"][key]
            rows = lines(logs / f"eval_predictions_{key}.jsonl")
            assert len(rows) == 400
            if key == "lora":
                passed = {r["case_id"] for r in rows if r["e2e_strict_ok"]}
                counts = []
                for task in ("no_tool", "single", "parallel", "conditional"):
                    group = [r for r in rows if r["query_type"] == task]
                    assert len(group) == 100
                    counts.append(str(sum(r["e2e_strict_ok"] for r in group)))
                by_task.append(f"|{size}|" + "|".join(counts) + "|")
                if previous:
                    smaller, prior = previous
                    paired.append(f"|{smaller} → {size}|{len(passed - prior)}|"
                                  f"{len(prior - passed)}|{len(passed) - len(prior):+d}|")
                previous = size, passed
            c = p["overall"]
            good = sum(r["e2e_strict_ok"] for r in rows)
            conditional = mean(r["plan_ok"] for r in rows if r["query_type"] == "conditional")
            e = p["energy"]["energy_j"]
            per_pass = f"{e/good:.2f}" if good else "—"
            table.append(f"|{size}|[{title}]({report_link(logs)}/eval_predictions_{key}.jsonl)|"
                         f"{mean(map(sample_f1, rows)):.2%}|{c['plan_accuracy']:.2%}|"
                         f"{conditional:.2%}|{c['diagnosis_macro_f1']:.2%}|"
                         f"{good/400:.2%} ({good})|{c['avg_latency_ms']/1000:.3f}|"
                         f"{e/400:.2f}|{per_pass}|")
    return tuple("\n".join(rows) for rows in (table, by_task, paired, training))


if __name__ == "__main__":
    table, by_task, paired, training = rebuild()
    (REPORTS / "WEIGHTED_LORA.md").write_text(f"""# Qwen3 加权 LoRA 对比

Frigg RTX PRO 6000 Blackwell，BF16，v6 固定测试集 400 题，每类 100 题。Minimal 和 LoRA 使用相同短提示，Neither 使用统一长提示。按[原评分规则](MAIN_METRICS.md)重放所有输出并复核功耗。括号内为严格通过题数，条件计划准确率只统计条件题。

|规模|方法|Sample-F1|计划准确率|条件计划|诊断 Macro-F1|严格成功率|推理秒/题|J/题|J/成功|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
{table}

## 加权 LoRA 在哪些题上有提升

各列均为 100 题中严格通过的题数。条件题要求模型根据工具返回值决定下一步，计划正确后还要通过最终答案评分。

|规模|无需工具|单工具|并行调用|条件调用|
|---|---:|---:|---:|---:|
{by_task}

按同一题的 case_id 配对，统计更换模型后严格评分发生变化的题数。

|模型变化|失败转成功|成功转失败|净增加|
|---|---:|---:|---:|
{paired}

## 训练与选模

训练集 1,600 段对话展开为 3,000 个助手回合，每次更新的有效批量为 16，训练 3 个 epoch，每 94 步在 200 题验证集评估。按四类任务的计划准确率和严格成功率均值选模，并列取最早一步。总电量含 6 次验证、加载和合并，仅统计 GPU。

|规模|微批量 × 累积次数|选中步数|验证严格成功率|总分钟|GPU Wh|
|---|---:|---:|---:|---:|---:|
{training}

各规模均使用 rank 16、alpha 32、学习率 0.00015 和相同加权规则。各尺寸共用 [train_standard_lora.sh](../../platforms/workstation/lora_training/train_by_variant/train_standard_lora.sh)，0.6B 追加 `--small`。推理批量均为 16，每题时间只统计参与的批量生成，不能代替 Jetson 单请求端到端实测。单次运行无法分离加权本身的因果贡献，也未检验分布外泛化。

在项目根目录运行 `./n12 python analysis/frigg/weighted_metrics.py` 可重新生成本表。
""")
