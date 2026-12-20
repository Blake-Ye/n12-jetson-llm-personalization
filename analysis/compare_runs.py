"""Recompute the N12 paired comparison from recorded predictions. No remote access."""
import csv
import math
import random
from collections import defaultdict
from statistics import mean
from weighted_report import ROOT, BOARD, PROFILES, RUNS, FT, lines, read, sample_f1, _aggregate
from main_metrics import REPORTS, report_link

out = ROOT / "results/n12-comparison"
out.mkdir(exist_ok=True)
cases = lines(FT/"data/v6/test.jsonl")
ids = [r["case_id"] for r in cases]
assert len(set(ids)) == len(ids) == 400
groups = defaultdict(list)
for i,r in enumerate(cases):
    groups[r["group_id"]].append(i)
assert len(groups) == 52
md = []
def table(title, cols, rows, note=""):
    md.extend(["", "## "+title, "", note, "", "|"+cols+"|","|---|"+"---:|"*cols.count("|")])
    for row in rows:
        assert len(row) == len(cols.split("|")), row
        md.append("|"+"|".join(map(str,row))+"|")

def export(name, data):
    with (out/f"{name}.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in data for k in r)),lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)

def quant(a,p):
    return sorted(a)[math.ceil(p*len(a))-1]

def ok(r):
    return int(r["e2e_strict_ok"])

def get(a, key):
    return sum(r[key] for r in a)

def scores(a):
    s=_aggregate(a)
    s["sample_f1"]=mean(map(sample_f1,a))
    for k in a[0]:
        if all(isinstance(r[k],bool) for r in a):
            s[k+"_fraction"]=mean(r[k] for r in a)
    return s

all_scores=[]; runtime=[]; types=[]; training=[]; phases=[]; imatrix=[]
rows={}; rates={}; costs={}; notes=[]; store=[]
for size,run in RUNS.items():
    logs=ROOT/"results"/run/"logs"
    train=read(logs/"train_energy_summary.json")
    evals=read(logs/"eval_summary.json")
    energy=train["energy"]
    best=max((r for r in train["val_epoch_metrics"] if "eval_agent_score" in r),key=lambda r:r["eval_agent_score"])
    training.append(dict(size=size,step=best["step"],val_strict=best["eval_strict_success"],**energy["overall"]))
    phases.extend(dict(size=size,phase=k,**v) for k,v in energy["phases"].items())
    for profile,label in PROFILES.items():
        name=size+" "+label
        key="prompt" if profile=="neither" else profile
        a=lines(BOARD/f"{size}-{profile}/predictions.jsonl")
        b=lines(logs/f"eval_predictions_{key}.jsonl")
        rows[name]=a
        assert [x["case_id"] for x in a]==[x["case_id"] for x in b]==ids
        for platform,data in [("Jetson",a),("Frigg",b)]:
            s=scores(data)
            all_scores.append(dict(platform=platform,model=name,**s))
            rates[platform,name]=s
            for kind in ("no_tool","single","parallel","conditional","dag_early_stop","dag_drilldown","tool_needed"):
                subset=[r for r in data if r["query_type"]==kind or r["dag_kind"]==kind or (kind=="tool_needed" and r["tool_needed"])]
                assert len(subset)==(300 if kind=="tool_needed" else 50 if kind.startswith("dag_") else 100)
                v=dict(platform=platform,model=name,task=kind,strict_count=sum(map(ok,subset)),**scores(subset))
                if platform=="Jetson":
                    v.update(wall_s=mean(r["wall_ms"] for r in subset)/1000,board_j=mean(r["board_j"] for r in subset))
                types.append(v)
        sec=[r["wall_ms"]/1000 for r in a]
        total=sum(sec)
        span=a[-1]["power_samples_s_w"][-1][0]-a[0]["power_samples_s_w"][0][0]
        j=get(a,"board_j")
        good=sum(map(ok,a))
        fe=evals["profiles"][key]["energy"]
        turns=[t["timings"] for r in a for t in r["server_turns"]]
        pre=get(turns,"prompt_ms")/1000
        dec=get(turns,"predicted_ms")/1000
        assert all(r["server_turns"][0]["timings"]["cache_n"]>0 for r in a)
        assert abs(j/400-read(BOARD/f"{size}-{profile}/summary.json")["board_j_per_query"])<1e-6
        cache=get(turns,"cache_n")
        fresh=get(turns,"prompt_n")
        assert cache+fresh==get(a,"total_input_tokens")
        new=get(turns,"predicted_n")
        d=dict(model=name,good=good,mean_s=mean(sec),p50_s=quant(sec,.5),p90_s=quant(sec,.9),p95_s=quant(sec,.95),p99_s=quant(sec,.99),max_s=max(sec),
               active_s=total,span_s=span,gap_s=span-total,success_per_hour=good*3600/total,requests_per_hour=400*3600/total,
               board_j=j,wh=j/3600,j_req=j/400,j_success=j/good,watts=j/total,peak_sample_w=max(w for r in a for t,w in r["power_samples_s_w"]),
               cached_fraction=cache/(cache+fresh),prefill_tokens=fresh,cache_tokens=cache,output_tokens=new,
               prefill_s=pre,decode_s=dec,other_s=total-pre-dec,decode_tok_s=(new-len(turns))/dec,
               **{"gpu_"+k:v for k,v in fe.items()})
        # Round only after dividing total energy, as in experiment_index.py.
        d['gpu_joules_per_query']=fe['energy_j']/len(b)
        d['gpu_joules_per_e2e_correct']=fe['energy_j']/sum(map(ok,b))
        runtime.append(d)
        costs[name]=d
        for r,q in zip(a,b):
            store.append(dict(model=name,case_id=r["case_id"],group_id=r["group_id"],task=r["query_type"],branch=r["dag_kind"],
                              jetson_ok=ok(r),frigg_ok=ok(q),seconds=r["wall_ms"]/1000,joules=r["board_j"],
                              **{k:v for k,v in r.items() if isinstance(v,bool) or k in ["num_tool_calls","num_llm_turns","total_input_tokens","total_output_tokens","gold_status","pred_status"]}))
        notes.append([name,sum(map(ok,b)),good,sum(ok(x) and not ok(y) for x,y in zip(b,a)),sum(ok(y) and not ok(x) for x,y in zip(b,a)),f"{(good-sum(map(ok,b)))/4:+.2f}"])
for prefix,split in [("","val"),("test-","test")]:
    for k in ("bf16","q4","imat"):
        path=ROOT/"results/frigg-imatrix-06"/(prefix+k)
        rec=read(path.with_suffix(".json"))
        a=lines(path.with_suffix(".jsonl"))
        imatrix.append(dict(split=split,variant=k,bytes=rec["bytes"],seconds=rec["seconds"],j_req=rec["j_per_request"],**scores(a)))
def contrast(l,r):
    a,b=rows[l],rows[r]
    rng=random.Random(42)
    pairs=[]
    for group in groups.values():
        pairs.append((len(group),sum(ok(b[i])-ok(a[i]) for i in group),sum(a[i]["board_j"]-b[i]["board_j"] for i in group)))
    x,y=[],[]
    for _ in range(10000):
        m,n,j=map(sum,zip(*rng.choices(pairs,k=len(pairs))))
        x.append(n*100/m)
        y.append(j/m)
    return dict(reference=l,candidate=r,gains=sum(ok(v) and not ok(u) for u,v in zip(a,b)),losses=sum(ok(u) and not ok(v) for u,v in zip(a,b)),
                gain_pp=(sum(map(ok,b))-sum(map(ok,a)))/4,pp_low=quant(x,.025),pp_high=quant(x,.975),
                saved_j=costs[l]["j_req"]-costs[r]["j_req"],j_low=quant(y,.025),j_high=quant(y,.975))
paired=[contrast(s+" "+k,s+" LoRA") for s in RUNS for k in ("Base","Prompt")]
paired.extend([contrast("0.6B LoRA","1.7B LoRA"),contrast("1.7B LoRA","4B LoRA"),contrast("4B Prompt","0.6B LoRA")])
for name,data in [("metrics",all_scores),("timing_energy",runtime),("tasks",types),("train",training),("phases",phases),("paired",paired),("imatrix",imatrix),("cases",store)]:
    export(name,data)
def fmt(x):
    return f"{x:.2f}"
def pct(x):
    return f"{x:.2%}"
def hms(t):
    m,s=divmod(round(t),60)
    return f"{m//60:02}:{m%60:02}:{s:02}"
def metric(n,k):
    return rates["Jetson",n][k]
def count(n,k):
    return next(d["strict_count"] for d in types if d["model"]==n and d["platform"]=="Jetson" and d["task"]==k)
md.extend(["# N12 实测结果对比","",
"同一套 v6 Test 400 题，52 个场景组。每组模型各执行一遍。原始问题和工具回放固定，端到端严格通过要求计划、JSON 格式、状态、动作、证据和摘要全部满足评分器。板端为 15 W 模式，单请求、Q4_K_M、FP16 KV、跨请求前缀缓存。Prompt 使用 Neither，Base 与合并后的 LoRA 使用 Minimal。","",
"九组请求内累计用时 **"+hms(sum(d["active_s"] for d in runtime))+"**，各组首题至末题跨度相加 **"+hms(sum(d["span_s"] for d in runtime))+"**。第一组首题至最后一组末题 **"+hms(rows["4B LoRA"][-1]["power_samples_s_w"][-1][0]-rows["0.6B Base"][0]["power_samples_s_w"][0][0])+"**，包含换模、冷却和中断间隔。全部请求窗口合计 **"+fmt(sum(d["wh"] for d in runtime))+" Wh**，无法由此推得整段实验用电。","",
"[九组实机报告与两种回本口径](ORIN_WEIGHTED.md) · [工作站基准](WEIGHTED_LORA.md) · [同引擎量化实验](IMATRIX_06.md)"])
table("响应时间与运行总时长","组别|均值 s|P50|P95|P99|最慢 s|请求累计|首末跨度|成功数/小时",
 [[d["model"],*[fmt(d[k]) for k in ("mean_s","p50_s","p95_s","p99_s","max_s")],hms(d["active_s"]),hms(d["span_s"]),round(d["success_per_hour"])] for d in runtime],
 "时间为时分秒。分位数用最近秩法。每小时成功数用严格成功数除以请求累计小时数，是无排队、无休息的折算值。首末跨度来自同一台板子的单调时钟。")
limits=(2,3,4,5,6,8,10,12,15)
table("给定等待时间内严格成功的请求数","组别|"+"|".join(f"{t} 秒" for t in limits),
 [[n,*[sum(ok(r) and r["wall_ms"]<=t*1000 for r in a) for t in limits]] for n,a in rows.items()],
 "每列分母均为 400。按原始完成时间事后统计，超时且答案正确也不计成功。时间限制是用于比较的示例，没有在设备上中断请求，不能推断强制超时的能耗。")
table("板端功耗和能耗","组别|成功数|平均 W|采样最高 W|总 Wh|J/请求|J/成功|每成功分摊秒",
 [[d["model"],d["good"],*[fmt(d[k]) for k in ("watts","peak_sample_w","wh","j_req","j_success")],fmt(d["active_s"]/d["good"])] for d in runtime],
 "VDD_IN 在每道题执行期间约每 100 ms 采样，按梯形积分。每个成功任务分摊了所有失败成本。采样最大值不能代表瞬态峰值。")
for title,fields in [
("工具选择与计划","Sample-F1 sample_f1 精确率 tool_precision 召回率 tool_recall Micro-F1 tool_f1 工具集 tool_set_accuracy 调用多重集 call_multiset_accuracy 计划 plan_accuracy 批次 batch_match_accuracy"),
("答案质量","严格JSON format_accuracy 状态 diagnosis_accuracy Macro-F1 diagnosis_macro_f1 动作 action_accuracy 证据 evidence_accuracy 摘要 summary_accuracy 宽松通过 pass_rate 严格通过 e2e_strict_accuracy")]:
    f=fields.split()
    table(title,"组别|"+"|".join(f[::2]),[[n,*[pct(metric(n,k)) for k in f[1::2]]] for n in rows],
        "Sample-F1 对每题等权，Micro-F1 汇总工具集合后算分。多重集保留调用次数。" if "工具" in title else "宽松通过允许解析器恢复 JSON，严格通过还要求原始 JSON 合规。")
table("按任务拆分严格成功数","组别|无需 /100|单工具 /100|并行 /100|条件 /100|应停止 /50|应继续 /50|需工具 /300",
 [[n,*[count(n,k) for k in ("no_tool","single","parallel","conditional","dag_early_stop","dag_drilldown","tool_needed")]] for n in rows],
 "条件题由应停止和应继续组成。需工具题包含单工具、并行和条件题。")
table("不同题型的实测成本","组别|无需工具|单工具|并行|条件|应停止|应继续",
 [[n,*[f'{d["wall_s"]:.2f} / {d["board_j"]:.2f}' for d in types if d["model"]==n and d["platform"]=="Jetson" and d["task"]!="tool_needed"]] for n in rows],
 "每格依次为平均秒数和平均焦耳，包含失败任务。错误地提前结束也可能缩短平均时间。")
table("失败发生在哪一步","组别|计划失败|计划通过后失败|其中格式错|状态错|动作错|证据错|摘要错|超预算",
 [[n,400-get(a,"plan_ok"),get(a,"plan_ok")-sum(map(ok,a)),*[sum(r["plan_ok"] and not r[k] for r in a) for k in ("strict_json_ok","status_ok","action_ok","evidence_ok","summary_ok")],get(a,"budget_exhausted")] for n,a in rows.items()],
 "前两列互斥。其后五种错误只统计计划通过的任务，可重叠。超预算统计所有题。")
table("生成过程与缓存","组别|工具/题|轮次/题|输入/题|未缓存/题|输出/题|缓存占比|预填充 s/题|解码 s/题|其余 s/题|解码 token/s",
 [[d["model"],metric(d["model"],"avg_tool_calls"),metric(d["model"],"avg_llm_turns"),metric(d["model"],"avg_input_tokens"),fmt(d["prefill_tokens"]/400),fmt(d["output_tokens"]/400),pct(d["cached_fraction"]),*[f"{d[k]/400:.3f}" for k in ("prefill_s","decode_s","other_s")],fmt(d["decode_tok_s"])] for d in runtime],
 "输入与输出按 token 数统计。每轮首 token 计入预填充，解码速度用其余 token 总数除以服务器解码秒数。其余包含模板、HTTP、工具回放和评分。缓存占比为复用 token 占全部输入的比例，不能由此直接推断节能幅度。")
table("场景差异对结论的影响","候选相对对照|新增成功|退步|净增百分点|95% 区间|节省 J/请求|95% 区间",
 [[d["candidate"]+" 对 "+d["reference"],d["gains"],d["losses"],fmt(d["gain_pp"]),f'{d["pp_low"]:.2f} 至 {d["pp_high"]:.2f}',fmt(d["saved_j"]),f'{d["j_low"]:.2f} 至 {d["j_high"]:.2f}'] for d in paired],
 "按 group_id 成对有放回抽取 52 组，重复 10,000 次，种子 42。百分位区间描述场景构成变化，不能覆盖重复运行的硬件误差、训练随机性或新设备上的表现。节省量为正表示候选更省电。")
table("从 Frigg 到 Jetson 的同题迁移","组别|Frigg 成功|Jetson 成功|对转错|错转对|净变化百分点",notes,
 "Frigg 为 BF16 Transformers 批量 16，Jetson 为 llama.cpp Q4 单请求，不能把差异全部归因于量化。")
table("Frigg 批量测试","组别|严格成功率|计划|诊断 Macro-F1|每题参与生成 s|400 题阶段 s|平均 W|GPU Wh|J/请求|J/成功|峰值显存 MiB",
 [[d["model"],*[pct(rates["Frigg",d["model"]][k]) for k in ("e2e_strict_accuracy","plan_accuracy","diagnosis_macro_f1")],fmt(rates["Frigg",d["model"]]["avg_latency_ms"]/1000),*[fmt(d["gpu_"+k]) for k in ("duration_s","avg_power_w","energy_wh","joules_per_query","joules_per_e2e_correct","peak_mem_mib")]] for d in runtime],
 "批量内题目共享生成时间。400 题阶段时长取功耗日志，不可把每题参与生成时间乘以 400。GPU 能耗只覆盖显卡。")
table("训练和选模","模型|选中步|验证严格|总分钟|纯训练分钟|总 Wh|训练阶段 Wh|平均 W|峰值显存 MiB",
 [[d["size"],d["step"],pct(d["val_strict"]),fmt(d["duration_s"]/60),fmt(p["duration_s"]/60),fmt(d["energy_wh"]),fmt(p["energy_wh"]),fmt(d["avg_power_w"]),d["peak_mem_mib"]] for d in training for p in phases if p["size"]==d["size"] and p["phase"]=="train"],
 "回本使用实际完整训练成本，包含加载、验证、保存和合并。峰值显存是整张 GPU 的采样值。0.6B 的微批量为 8，另外两款为 2，不能据此比较模型的最低显存需求。其他阶段见 phases.csv。")
table("RTX PRO 6000 上 0.6B LoRA 的量化对照","数据|格式|文件 MiB|严格通过|总秒数|毫秒/题|J/请求|J/成功",
 [[d["split"],d["variant"],fmt(d["bytes"]/2**20),pct(d["e2e_strict_accuracy"]),fmt(d["seconds"]),fmt(d["seconds"]*1000/d["count"]),fmt(d["j_req"]),fmt(d["j_req"]/d["e2e_strict_accuracy"])] for d in imatrix],
 "同一 llama.cpp 引擎，单请求和前缀缓存。q4 为普通 Q4_K_M，imat 为用 80 条训练轨迹校准的 Q4_K_M。验证集 200 题，测试集 400 题。")
md.extend(["","## 如何解读这些结果","",
"- 在 5 秒内要求答对时，0.6B LoRA 在这批题上通过 297 题。放宽到 8 秒后，1.7B LoRA 通过 324 题。允许 15 秒时，4B LoRA 通过 361 题。这些结果依赖题型比例和设备运行条件。",
"- 从 1.7B 到 4B，净增的 37 道成功题中，22 道来自需要继续查证的条件分支。两者平均功率相近，主要耗时都在解码，4B 的解码速度更慢。",
"- 同规模 LoRA 对 Prompt 的严格成功率提升在三档模型的场景重采样中均保持正值。每请求节能只有 0.6B 对 Prompt 的区间完全为正。回本表中的次数是一次实测下的估算。",
"- 0.6B 校准在验证集净增 10 题，测试集净减 5 题。现有证据不足以支持更换量化方案。",
"- 板端每组只跑一轮，0.6B 分段休息 20 秒，其他两档 5 秒。4B 加载时两次触发内存保护，分批重启后完成。功耗与温度为采样值。没有单独记录每个模型的进程峰值内存，也没有九组关闭缓存的配对对照。"])
md.extend(["","## 复核数据","","运行 `Jetson/.venv/bin/python analysis/compare_runs.py`。原评分器的全部汇总字段、逐题比较及训练各阶段记录见以下 CSV。","",
" · ".join(f"[{label}]({report_link(out)}/{key}.csv)" for label,key in zip(("评分","用时能耗","分题型","训练","训练阶段","成对差异","量化","逐题"),("metrics","timing_energy","tasks","train","phases","paired","imatrix","cases")))])
(REPORTS/"N12_COMPARISON.md").write_text("\n".join(md)+"\n")
