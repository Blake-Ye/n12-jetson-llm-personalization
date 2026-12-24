"""Rebuild the seven-metric table from the archived v6 logs without inference."""
import hashlib
import json
import os
from pathlib import Path
from statistics import mean

from compare_staged import extra_refusal
from eval_sft import _aggregate

HERE = Path(__file__).resolve().parents[2] / "platforms/workstation"
ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
REPORTS = ROOT / "docs/reports"
RUNS = [
    ("1.7B", "5dt9VGV0"), ("4B", "4b-8gFQKlVV"),
    *((size, folder + "/" + sub) for size, sub in [("1.7B", "small"), ("4B", "large")]
      for folder in ("zerolPK5l4uI", "stageNPPpNaPI", "paper7w0Gziax")),
    ("1.7B", "paper7w0Gziax/text_small"), ("4B", "paper7w0Gziax/text_large"),
]


def report_link(path):
    """Build a Markdown link target relative to the historical reports."""
    return Path(os.path.relpath(path, REPORTS)).as_posix()


def sample_f1(row):
    # Score unique tool names per question. Two empty sets mean a correct no-tool decision.
    actual = {o["tool"] for o in row["observations"]}
    gold = set(row["expected_all_tools"])
    return 2 * len(actual & gold) / (len(actual) + len(gold)) if actual or gold else 1.0


def main():
    test = (ROOT / "platforms/data_generation/data/v6/test.jsonl").read_bytes()
    ids = [json.loads(s)["case_id"] for s in test.splitlines()]
    assert len(set(ids)) == len(ids) == 400
    tables = {"1.7B": [], "4B": []}
    for size, folder in RUNS:
        logs = RESULTS / ("n12-v6-" + folder) / "logs"
        report = json.loads((logs / "eval_summary.json").read_text())
        assert report["dataset_sha256"] == hashlib.sha256(test).hexdigest()
        assert report["config"]["eval_batch_size"] == 16
        zero = report["config"].get("no_system_prompt", False)
        for name, p in report["profiles"].items():
            file = logs / f"eval_predictions_{name}.jsonl"
            rows = [json.loads(s) for s in file.read_text().splitlines()]
            assert [r["case_id"] for r in rows] == ids
            assert all(r["total_latency_ms"] > 0 for r in rows)
            scores = _aggregate(rows)
            assert scores == p["overall"]
            elapsed = mean(r["total_latency_ms"] for r in rows) / 1000
            assert abs(elapsed * 1000 - scores["avg_latency_ms"]) <= 0.006
            good = sum(r["e2e_strict_ok"] for r in rows)
            assert good == p["strict_success_count"]
            energy = p["energy"]["energy_j"]
            if good:
                assert abs(energy / good - p["joules_per_strict_success"]) < 0.001
            label = ("Zero" if name == "base" else "LoRA + Zero") if zero else {
                "base": "Baseline", "prompt": "Prompt v2", "lora": "LoRA + Minimal"
            }.get(name, name)
            success = energy / good if good else None
            values = [f"[{label}]({report_link(file)})",
                      f"{mean(map(sample_f1, rows)):.2%}", f"{scores['plan_accuracy']:.2%}",
                      "—" if zero else f"{scores['diagnosis_macro_f1']:.2%}",
                      "—" if zero else f"{good/len(rows):.2%}",
                      f"{elapsed:.3f}", f"{energy/len(rows):.2f}",
                      "—" if zero or success is None else f"{success:.2f}"]
            tables[size].append("|" + "|".join(values) + "|")
            if not zero and sum(map(extra_refusal, rows)):
                print(size, label, "strict vs expanded refusal count", good,
                      good + sum(map(extra_refusal, rows)))
    assert [len(t) for t in tables.values()] == [16, 14]
    body = Path(__file__).resolve().with_name("metrics_notes.md").read_text().rstrip()
    for size, lines in tables.items():
        body += f"\n\n## Qwen3-{size}\n\n"
        body += "|实验（点击查看逐题记录）|Sample-F1|计划准确率|诊断 Macro-F1|严格成功率|推理秒/题|J/题|J/成功任务|\n"
        body += "|---|---:|---:|---:|---:|---:|---:|---:|\n" + "\n".join(lines)
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "MAIN_METRICS.md").write_text(body + "\n")


if __name__ == "__main__":
    main()
