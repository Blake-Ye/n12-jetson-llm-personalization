"""Offline audit of three rotated rounds. Keep matched and live workloads separate."""
import json
from pathlib import Path
import sys
from statistics import mean

MODES = ("off", "within", "cache")


def totals(rows):
    times = [t["timings"] for row in rows for t in row["server_turns"]]
    n = len(rows)
    energy = sum(r["board_j"] for r in rows)
    seconds = sum(r["wall_ms"] for r in rows)/1000
    processed = sum(t["prompt_n"] for t in times)
    reused = sum(t["cache_n"] for t in times)
    return dict(n=n, watts=energy/seconds, joules=energy/n, seconds=seconds/n,
                logical=(processed+reused)/n, prefill=processed/n, hit=100*reused/(processed+reused),
                output=sum(t["predicted_n"] for t in times)/n,
                prefill_ms=sum(t["prompt_ms"] for t in times)/n,
                plan=sum(r["plan_ok"] for r in rows), strict=sum(r["e2e_strict_ok"] for r in rows))


def read_run(folder):
    meta = json.loads((folder/"metadata.json").read_text())
    assert meta["cache_pilot"] and meta["profile"] == "prompt" and meta["split"] == "val"
    mode = "cache" if meta["cache"] else "within" if meta["within"] else "off"
    rows = list(map(json.loads, (folder/"predictions.jsonl").read_text().splitlines()))
    assert [r["idx"] for r in rows] == [0, 2, 3, 5, 6, 7, 9, 14]
    for r in rows:
        points = r["power_samples_s_w"]
        assert all(0 < b-a < 0.5 and min(x,y)>0 for (a,x),(b,y) in zip(points,points[1:]))
        area = sum((b-a)*(x+y)/2 for (a,x),(b,y) in zip(points, points[1:]))
        assert abs(area-r["board_j"]) < 1e-5
        assert abs((points[-1][0]-points[0][0])*1000-r["wall_ms"]) < .01
        turns = [t["timings"] for t in r["server_turns"]]
        assert sum(t["cache_n"]+t["prompt_n"] for t in turns) == r["total_input_tokens"]
        assert sum(t["predicted_n"] for t in turns) == r["total_output_tokens"]
        if mode != "cache":
            assert not turns[0]["cache_n"]
        if mode == "off":
            assert not any(t["cache_n"] for t in turns)
    if mode != "off":
        assert sum(t["timings"]["cache_n"] for r in rows for t in r["server_turns"][1:]) > 0
    if mode == "cache":
        assert sum(r["server_turns"][0]["timings"]["cache_n"] for r in rows) > 0
    return mode, rows, tuple(meta[k] for k in ("system_sha256","model_sha256","data_sha256","build"))


def table(groups):
    print("|复用范围|题次|平均 W|J/题|秒/题|逻辑输入/题|实际预填/题|命中率|输出/题|预填 ms/题|计划正确|严格成功|")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for mode, rows in groups.items():
        t = totals(rows)
        print("|{}|{}|{:.3f}|{:.2f}|{:.3f}|{:.1f}|{:.1f}|{:.2f}%|{:.1f}|{:.1f}|{}|{}|".format(mode,*t.values()))
    print()
    ref = totals(groups["off"])
    for name in ["within","cache"]:
        current = totals(groups[name])
        print(f"- {name} 相对 off 的变化 " + "，".join(
            f"{label} {100*(current[k]/ref[k]-1):+.2f}%" for label,k in
            [("平均功率","watts"),("每题能耗","joules"),("耗时","seconds"),("预填 token","prefill")]))


def main(root):
    runs = [read_run(f) for f in sorted(root.glob("prompt-val-*"))]
    assert len({sig for _,_,sig in runs}) == 1
    assert [m for m,_,_ in runs] == list(MODES+MODES[1:]+MODES[:1]+MODES[2:]+MODES[:2])
    groups = {mode: [row for m,rows,_ in runs if mode==m for row in rows] for mode in MODES}
    print("# Orin Nano · 缓存单项实验\n\nQwen3-1.7B Q4_K_M，Prompt v2，单槽 F16 KV，15 W 模式。8 道验证题各跑三轮。每组先用相同的独立题预热，预热不计入。VDD_IN 约 10 Hz 梯形积分，平均功率为总能耗除以总任务时间。\n")
    table(groups)
    for m,rows in groups.items():
        first = sum(r["server_turns"][0]["timings"]["cache_n"] for r in rows)
        later = sum(t["timings"]["cache_n"] for r in rows for t in r["server_turns"][1:])
        print(f"- {m} 首轮命中 {first}，后续轮次命中 {later} token。")
    matched = {m: [] for m in MODES}
    for trio in zip(*groups.values(), strict=True):
        assert len({r["case_id"] for r in trio}) == 1
        if len({(tuple((t["prompt_sha256"],t["timings"]["predicted_n"], t["timings"]["prompt_n"]+t["timings"]["cache_n"]) for t in r["server_turns"]),tuple(r["turn_outputs"])) for r in trio}) == 1:
            for mode,r in zip(MODES,trio):
                matched[mode].append(r)
    print("\n## 三组每轮输入与输出完全一致的配对题次\n")
    if matched["off"]:
        table(matched)
    print("\n## 各轮 J/题\n")
    for m,rows in groups.items():
        print(f"- {m} " + " / ".join(f'{totals(rows[i:i+8])["joules"]:.2f}' for i in (0,8,16)))
    print("\n只复用同题历史用 within，跨题也复用用 cache。命中减少的是预填计算量，逻辑输入仍在上下文中。各题次并非独立新样本，不能用这 8 题估计完整验证集精度。")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
