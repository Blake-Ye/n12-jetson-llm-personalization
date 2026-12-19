"""Re-score the six Frigg GGUF runs and compare changes on aligned case IDs."""
from weighted_metrics import ROOT, RESULTS, read, lines
from main_metrics import REPORTS, report_link
from eval_sft import _case_steps, _aggregate

HERE = ROOT / "references/llm-tool-use-ft"
OUT = RESULTS / "frigg-imatrix-06"
PROMPT = (HERE / "prompts/base.md").read_text()


def audit(name, cases):
    rows = lines(OUT/f"{name}.jsonl")
    summary = read(OUT/f"{name}.json")
    assert len(rows) == len(cases)
    assert _aggregate(rows) == summary["metrics"]
    for i, (row, case) in enumerate(zip(rows, cases, strict=True)):
        steps = _case_steps(case, i, PROMPT, max_tool_calls=6, max_retries=0)
        next(steps)
        for turn, output in enumerate(row["turn_outputs"], 1):
            try:
                steps.send((output, 0, 0, 0))
            except StopIteration as done:
                assert turn == len(row["turn_outputs"])
                for key in ("case_id", "query_type", "plan_ok", "e2e_strict_ok", "pred_status", "observations"):
                    assert done.value[key] == row[key]
                break
        else:
            raise ValueError(row["case_id"])
    start, end = summary["gpu_mj"]
    assert summary["j_per_request"] == (end-start)/1000/len(rows)
    return rows, summary


def main():
    report = ["# RTX PRO 6000 上的 Qwen3-0.6B LoRA 量化校准对照", "",
        "同一合并权重，llama.cpp b671865，CUDA 全层卸载，单槽、4096 上下文、FP16 KV、前缀缓存、贪心生成。用训练集按工具调用模式等比例抽取的 80 段对话校准（种子 42），保留工具定义、完整对话及特殊标记。imatrix 处理 43 个 2048 token 块，量化器加载 196 项。未使用验证集和测试集校准。", "",
        f"[校准样本行号，从 0 开始]({report_link(OUT)}/train_ids.json) · [权重和校准文件哈希]({report_link(OUT)}/hashes.txt)", ""]
    for split in ("val","test"):
        cases = lines(HERE/f"data/v6/{split}.jsonl")
        report += [f"## {split} · {len(cases)} 题", "",
            "|权重|MiB|严格成功|条件题通过|计划准确率|诊断 Macro-F1|毫秒/请求|GPU J/请求|GPU J/成功|",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        passed = {}
        for label in ("bf16","q4","imat"):
            name = ("test-" if split == "test" else "") + label
            rows, summary = audit(name, cases)
            passed[label] = {r["case_id"] for r in rows if r["e2e_strict_ok"]}
            good = len(passed[label])
            n = len(rows)
            cond = [r for r in rows if r["query_type"]=="conditional"]
            m = summary["metrics"]
            cost = summary["j_per_request"]
            title = {"bf16":"BF16","q4":"Q4_K_M","imat":"Q4_K_M + imatrix"}[label]
            report.append(f"|[{title}]({report_link(OUT)}/{name}.json)|{summary['bytes']/1048576:.3f}|"
                          f"{good/n:.2%} ({good})|{sum(r['e2e_strict_ok'] for r in cond)}/{len(cond)}|"
                          f"{m['plan_accuracy']:.2%}|{m['diagnosis_macro_f1']:.2%}|"
                          f"{summary['seconds']*1000/n:.2f}|{cost:.2f}|{cost*n/good:.2f}|")
        q, i, b = passed["q4"], passed["imat"], passed["bf16"]
        report += ["", f"按同题配对，校准相对普通 Q4 新通过 {len(i-q)} 题，退步 {len(q-i)} 题，净变化 {len(i)-len(q):+d} 题。BF16 通过而普通 Q4 未通过的 {len(b-q)} 题中，校准追回 {len((b-q)&i)} 题。", ""]
    report += ["测试顺序为验证集 BF16、普通 Q4、校准 Q4，测试集反向。各轮预热三条验证请求，验证集包含这三题。NVML 读取 GPU 累计能量差，计时包含本地 HTTP、回放、评分及日志写入，不含模型加载、预热、校准和量化。各跑一次，微小能耗差不宜外推。此表无法替代 Jetson 的板端实测。", "",
               "从项目根目录执行 `Jetson/.venv/bin/python references/llm-tool-use-ft/imatrix_report.py` 复核并重建。"]
    (REPORTS/"IMATRIX_06.md").write_text("\n".join(report)+"\n")


if __name__ == "__main__":
    main()
