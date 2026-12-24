"""Compare the fresh Q8_0 sweep with the original Q4_K_M runs, without pooling repeats."""
import math
from statistics import mean

from energy_analysis import describe, by_task, overview
from weighted_report import DATA, ROOT, FT, audit_row, digest, lines, read, sample_f1, _aggregate
from size_metrics import BLIND, blind_costs
from guard import check

DIR = ROOT / "results/jetson-q8"


def extras(rows):
    times = sorted(r["wall_ms"]/1000 for r in rows)
    turns = [s["timings"] for r in rows for s in r["server_turns"]]
    cached = sum(t["cache_n"] for t in turns)
    new = sum(t["prompt_n"] for t in turns)
    generated = sum(t["predicted_n"] for t in turns)
    actual = [{o["tool"] for o in r["observations"]} for r in rows]
    gold = [set(r["expected_all_tools"]) for r in rows]
    hits = sum(len(a & g) for a,g in zip(actual,gold))
    pred, ref = sum(map(len,actual)), sum(map(len,gold))
    # Count correct diagnoses among true memory-growth cases, even if the summary fails.
    memory = [r for r in rows if r["gold_status"] == "memory_growth"]
    return dict(tool_micro_precision=hits/pred if pred else "", tool_micro_recall=hits/ref if ref else "",
                summary_accuracy=mean(r["summary_ok"] for r in rows),
                status_accuracy=mean(r["status_ok"] for r in rows),
                memory_growth_n=len(memory), memory_growth_hits=sum(r["status_ok"] for r in memory),
                calls=mean(r["num_tool_calls"] for r in rows), turns=len(turns)/len(rows),
                exhausted=sum(r["budget_exhausted"] for r in rows),
                p50_s=times[math.ceil(.50*len(rows))-1], p95_s=times[math.ceil(.95*len(rows))-1],
                prefill_tokens=new/len(rows), output_tokens=generated/len(rows),
                cache_fraction=cached/(cached+new),
                decode_tok_s=1000*(generated-len(turns))/sum(t["predicted_ms"] for t in turns))


# Summarize board limits separately from model scores so memory headroom stays visible.
def thermals(name, confirm):
    initial = read(DIR/f"{name}-init.json")
    for block in (["load", "test", "blind"] if confirm else ["load", "test"]):
        path = DIR/f"{name}-{block}.thermal.jsonl"
        points = lines(path)
        assert points and all(a["time"] < b["time"] for a,b in zip(points,points[1:]))
        for p in points:
            check(p,initial)
            assert p["rpm"] > 0 and p["available_mib"] >= 700 and max(p[k] for k in ("cpu","gpu","tj")) < 67
        yield dict(run=name, block=block, samples=len(points), peak_tj=max(p["tj"] for p in points),
                   min_available_mib=min(p["available_mib"] for p in points),
                   peak_swap_rise_mib=max([0]+[p["swap_mib"]-initial["swap_mib"] for p in points]),
                   min_rpm=min(p["rpm"] for p in points), new_oc_events=0, sha256=digest(path))


# Report conditional confirmation only for configurations with a recorded run.
def confirmation(path, label, cases, cfg=None):
    rows = lines(path)
    prompt = (FT/"prompts/base.md").read_text()
    for i,(case,r) in enumerate(zip(cases,rows,strict=True)):
        if cfg:
            assert all(r[k]==cfg[k] for k in ("system_sha256","model_sha256"))
        assert r["idx"]==i and r["group_id"]==case["group_id"]
        audit_row(case,i,prompt,r)
    pairs = {}
    # One pair passes only when both the stop and continue cases pass the strict check.
    for case,r in zip(cases,rows):
        pairs.setdefault(r["group_id"],[]).append(r["e2e_strict_ok"])
    assert len(pairs)==100 and all(len(pair)==2 for pair in pairs.values())
    ok = sum(r["e2e_strict_ok"] for r in rows)
    return dict(dataset="e4-confirmation", platform="Jetson", model=label,n=len(rows),strict_count=ok,
                strict_fraction=ok/len(rows), pair_strict_count=sum(map(all,pairs.values())),
                sample_f1=mean(map(sample_f1,rows)), plan=mean(r["plan_ok"] for r in rows),
                diagnosis_macro_f1=_aggregate(rows)["diagnosis_macro_f1"],
                **blind_costs(path,{c["case_id"]:c for c in cases},rows), **extras(rows),
                source=str(path.relative_to(ROOT)),source_sha256=digest(path))


def render(metrics, deltas, confirm, health):
    md = ["# Jetson 4-bit 与 8-bit 配对结果", "",
          "同一组 400 题，Jetson 15 W 模式，单请求，验证集预热并开启前缀缓存。4-bit 为原始实测，8-bit 为本次全量复测。以下不混入旧 8-bit 结果。工具返回来自冻结快照。", "",
          "[全指标](precision.csv) · [8-bit 减 4-bit 的配对区间](precision_delta.csv) · [分题型](precision_tasks.csv) · [条件确认](precision_condition.csv) · [条件配对](precision_condition_delta.csv) · [硬件监控](precision_health.csv)", "",
          "|尺寸|方案|通过 4 → 8 /400|差值及 95% 区间（百分点）|秒/题 4 → 8|J/题 4 → 8|J/成功 4 → 8|",
          "|---|---|---:|---:|---:|---:|---:|"]
    def change(a,b,k):
        return f"{a[k]:.2f} → {b[k]:.2f}"
    for a,b,d in zip(metrics[::2],metrics[1::2],deltas,strict=True):
        md.append(f"|{b['size']}|{b['method']}|{a['strict_count']} → {b['strict_count']}|"
                  f"{d['strict_pp']:+.2f} [{d['strict_pp_low']:.2f}, {d['strict_pp_high']:.2f}]|"
                  + "|".join(change(a,b,k) for k in ("seconds_per_query","j_per_query","j_per_success"))+"|")
    md += ["", "## 条件确认集", "", "同一问法配停止和继续两种结果，两题都通过才计一对。沿用已有确认集，不宣称新盲测。", "",
           "|尺寸|方案|通过 4 → 8 /200|成对通过 4 → 8 /100|秒/题 4 → 8|J/题 4 → 8|","|---|---|---:|---:|---:|---:|"]
    for a,b in zip(confirm[::2],confirm[1::2],strict=True):
        size,method,_=describe(b["model"])
        md.append(f"|{size}|{method}|{a['strict_count']} → {b['strict_count']}|"
                  f"{a['pair_strict_count']} → {b['pair_strict_count']}|{change(a,b,'seconds_per_query')}|{change(a,b,'j_per_query')}|")
    md += ["", "## 测量范围", "",
           f"本轮记录的最高结温 {max(r['peak_tj'] for r in health):.2f} °C，最低可用内存 {min(r['min_available_mib'] for r in health)} MiB，单组最大交换内存增量 {max(r['peak_swap_rise_mib'] for r in health)} MiB，无新增过流事件。",
           "", "整板 VDD_IN 每 0.1 秒采样，按请求积分，含失败请求，排除组间冷却、加载和预热。J/成功为总能耗除以严格通过数。回本请求数按训练 GPU 焦耳除以同尺寸同精度相对 Prompt 的每题节能量向上取整，空白表示不适用或没有正节能量。",
           "", "工具精确率和召回率按题内去重后全局汇总，Sample-F1 按题等权，计划准确率另查参数和调用顺序。延迟分位用最近秩。缓存比例按输入 token 加权。解码速度每轮扣除首 token。",
           "", "95% 区间按场景组配对重采样，主集 52 组，确认集 100 对。区间反映题目构成的波动，无法排除分批运行时的硬件状态差异。", ""]
    return "\n".join(md)


def artifacts(index, board, general, training_j, cases, chunks, draws):
    files = (DIR/"files.sha256").read_text().splitlines()
    assert len(files)==len(set(files))==105
    for row in files:
        sha,path = row.split()
        assert digest(DIR/path)==sha, path
    cfg = read(DIR/"freeze.json")
    assert cfg["sha"]==digest(BLIND) and cfg["test"]==digest(index.TEST) and cfg["val"]==digest(DATA/"v6/val.jsonl")
    controls = {r["model"]:ROOT/r["source"] for r in general
                if r["dataset"]=="e4-confirmation" and r["model"].endswith(" Q4")}
    blind = lines(BLIND)
    metrics, deltas, confirm, paired, health = [], [], [], [], []
    selected = {}
    for name,m in cfg["models"].items():
        hi = m["label"]
        lo = hi[:-1]+"4"
        meta = read(DIR/name/"metadata.json")
        assert all(meta[k]==m[k] for k in ("model","model_sha256","system_sha256","profile"))
        assert meta["build"]==cfg["build"] and meta["warm_val"] and meta["paced"] and meta["sample_period_s"]==.1
        score,rows = index.read_run("Jetson",hi,DIR/name/"predictions.jsonl",None,cases)
        # Check the initial inputs before pairing runs. Later turns may legitimately diverge.
        assert all(x["server_turns"][0]["prompt_sha256"]==y["server_turns"][0]["prompt_sha256"]
                   for x,y in zip(board[lo][1],rows,strict=True))
        selected[lo] = board[lo]
        selected[hi] = score,rows,index.samples(rows,chunks,draws,True)
        for label in (lo,hi):
            size,method,precision=describe(label)
            data,records,_=selected[label]
            metrics.append(dict(size=size,method=method,precision=precision,**data,**extras(records)))
        deltas.append(index.differences("Jetson",selected[hi],selected[lo]))
        health.extend(thermals(name,m["confirm"]))
        if m["confirm"]:
            a = confirmation(controls[lo],lo,blind)
            b = confirmation(DIR/f"{name}-blind.jsonl",hi,blind,m)
            confirm.extend([a,b])
            pair, = index.conditional_pairs([a,b])
            assert pair["left"]==hi
            paired.append(pair)
    assert len(selected)==30 and len(confirm)==14 and len(health)==37
    for r in metrics:
        stem,precision=r["model"].rsplit(" ",1)
        # Recover training energy only when each request saves joules against the matched prompt.
        prompt=selected[f"{r['size']} Neither {precision}"][0]
        saved=prompt["j_per_query"]-r["j_per_query"]
        r["payback_requests"]=math.ceil(training_j[stem]/saved) if stem in training_j and saved>0 else ""
    tables = dict(precision=metrics, precision_delta=deltas, precision_tasks=list(by_task(selected)),
                  precision_condition=confirm, precision_condition_delta=paired, precision_health=health)
    return {"overview.md":overview(selected,confirm), "8bit.md":render(metrics,deltas,confirm,health),
            **{k+".csv":index.encode(v) for k,v in tables.items()}}
