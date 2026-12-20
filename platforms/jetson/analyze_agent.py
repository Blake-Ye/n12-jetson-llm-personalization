"""Recheck the live Agent interface's power and token accounting offline."""
from collections import Counter
from pathlib import Path
import json
import sys


def analyze(path):
    rows = list(map(json.loads, path.read_text().splitlines()))
    assert len(rows) == 36
    assert len(Counter((r["rep"], r["mode"], r["case_id"]) for r in rows)) == len(rows)
    print("# PydanticAI Agent 单项测量\n")
    print("Qwen3-1.7B Q4_K_M，Prompt v2。使用 /v1/chat/completions、固定回放、每类一题，轮换顺序重复 3 次。每组用另一题预热，未计入。VDD_IN 按时间积分，框架失败同样计入。\n")
    print("|模式|题次|平均 W|J/题|秒/题|逻辑输入/题|实际预填/题|命中率|输出/题|框架失败|")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    ids = [r["case_id"] for r in rows[:4]]
    assert len(set(ids)) == 4
    for mode in ("off", "within", "prefix"):
        items = [r for r in rows if r["mode"] == mode]
        assert [r["case_id"] for r in items] == ids*3
        for r in items:
            p = r["power_samples_s_w"]
            assert all(0 < b-a < .5 and min(x,y)>0 for (a,x),(b,y) in zip(p,p[1:]))
            assert abs(sum((b-a)*(x+y)/2 for (a,x),(b,y) in zip(p,p[1:]))-r["board_j"])<1e-5
            assert abs((p[-1][0]-p[0][0])*1000-r["wall_ms"])<.01
            assert sum(t["input"] for t in r["turns"])==r["logical"]==r["prefill"]+r["cached"]
            assert sum(t["cached"] for t in r["turns"])==r["cached"]
        first = sum(r["turns"][0]["cached"] for r in items)
        later = sum(t["cached"] for r in items for t in r["turns"][1:])
        assert (first>0) == (mode=="prefix") and (later>0) == (mode!="off")
        n = len(items)
        energy, ms, logical, prefill, output = [sum(r[k] for r in items) for k in
                                              ("board_j","wall_ms","logical","prefill","output")]
        print(f"|{mode}|{n}|{energy*1000/ms:.3f}|{energy/n:.2f}|{ms/n/1000:.3f}|"
              f"{logical/n:.1f}|{prefill/n:.1f}|{100*(1-prefill/logical):.2f}%|{output/n:.1f}|"
              f'{sum(r["outcome"]=="failed" for r in items)}|')
    print("\n框架正常返回不代表诊断正确。该表衡量完整 Agent 调用成本，和原生文本回放的输入模板、工具表示、题目范围不同。")


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))
