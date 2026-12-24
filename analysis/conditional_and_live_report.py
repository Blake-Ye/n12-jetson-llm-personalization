"""Audit plan-correct failures and compute paired, scenario-clustered comparisons."""
import csv
import io
import json
from collections import Counter, defaultdict
from statistics import mean, stdev
from weighted_report import DATA, ROOT, BOARD, FT, audit_row, digest, lines, read
from plan import summary_matches

BASE=ROOT/'results/closure'
FOLLOW=ROOT/'results/follow-80G4wjLA'
MODELS={'17-e0-q4':BOARD/'1.7B-lora','17-e3-q4':FOLLOW/'orin/17-lora-q4',
        '17-e3-q8':FOLLOW/'orin/17-lora-q8','4b-e0-q4':BOARD/'4B-lora'}

def failures(rows):
    # Classify the first failed summary check without changing the frozen scorer.
    import sys
    def trace(frame,event,arg):
        if frame.f_code==summary_matches.__code__ and event=='return' and arg is False:
            loc=frame.f_locals
            detail.append(f"{loc['number']} {loc['unit']}" if 'number' in loc else
                          loc.get('obs',{}).get('tool','length'))
        return trace
    results=[]
    for r,c in zip(rows,lines(DATA/'v6/test.jsonl'),strict=True):
        assert r['case_id']==c['case_id']
        if not r['plan_ok'] or r['e2e_strict_ok']:
            continue
        s=json.loads(r['final_raw_output'])['summary']
        detail=[]
        old=sys.gettrace()
        try:
            sys.settrace(trace)
            valid=summary_matches(c,s,r['observations'])
        finally:
            sys.settrace(old)
        assert valid==r['summary_ok'] and r['strict_json_ok'] and r['evidence_ok']
        assert r['status_ok']==r['action_ok']
        why=detail[0] if detail else ''
        category=('length' if why=='length' else 'coverage' if why.startswith('get_')
                  else 'percent' if why.endswith('%') else 'watt' if why.endswith('W')
                  else 'temperature' if why else '')
        data=[o['data'] for o in r['observations'] if o['ok']]
        growth=next((100*(v[-1]-v[0])/v[0] for d in data if (v:=d.get('rss_kib'))),None)
        load=next((d['load_1m'] for d in data if 'load_1m' in d),None)
        results.append([r['idx'],r['case_id'],r['gold_status'],r['pred_status'],
                        r['status_ok'],category,why,len(s.split()),growth,load,s])
    assert len(results)==36
    with io.StringIO(newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(['idx','case','gold','pred','status_and_action_ok','summary_rejection','detail','words','RSS_growth_pct','load_1m','summary'])
        w.writerows(results)
        return f.getvalue()

def final():
    cfg=read(BASE/'freeze.json')
    assert digest(BASE/'blind.jsonl')==cfg['sha']
    prompt=(FT/'prompts/base.md').read_text()
    test=lines(DATA/'v6/test.jsonl')
    blind=lines(BASE/'blind.jsonl')
    output={}
    for name in cfg['models']:
        sha=read(MODELS[name]/'metadata.json')['model_sha256']
        def validate(tag,items):
            rows=lines(BASE/f'{name}-{tag}.jsonl')
            for (i,c),r in zip(items,rows,strict=True):
                assert r['model_sha256']==sha and r['system_sha256']==digest(FT/'prompts/base.md')
                audit_row(c,i,prompt,r)
            return rows
        rows=validate('blind',enumerate(blind))
        groups=defaultdict(list)
        for r in rows:
            groups[r['group_id']].append(r['e2e_strict_ok'])
        assert len(groups)==100 and all(len(v)==2 for v in groups.values())
        reps=[validate(f'repeat-{i}',[(j,test[j]) for j in cfg['repeat']]) for i in range(cfg['rounds'])]
        def spread(field):
            # Estimate variation between repeat means on the same questions.
            vals=[mean(r[field] for r in rep) for rep in reps]
            return dict(rounds=vals,avg=mean(vals),sd=stdev(vals))
        output[name]=dict(plan=sum(r['plan_ok'] for r in rows),strict=sum(r['e2e_strict_ok'] for r in rows),
                          pairs=sum(all(v) for v in groups.values()),repeat_j=spread('board_j'),
                          repeat_ms=spread('wall_ms'),repeat_success=spread('e2e_strict_ok'))
    return output

def supplemental(output,failures_csv):
    report=['# 补充核验','', '[统一主表](README.md) · [冻结设计](design.md) · [盲测结果](blind_results.json) · [逐题错误](failures.csv) · [现场日志](live.jsonl)','',
            '## 1.7B Jetson 新条件集','',
            '三组沿用已冻结权重，使用新写的 20 种句式、100 个不同请求、每个请求两种观测。沿用六条已知依赖和相同观测生成逻辑。题目未用于训练或选模，开发者自行生成，不能代表陌生工具或第三方评价。','',
            '|配置|计划 /200|严格成功 /200|成对成功 /100|','|---|---:|---:|---:|']
    for name,r in output.items():
        report.append(f"|{name}|{r['plan']}|{r['strict']}|{r['pairs']}|")
    with io.StringIO(failures_csv) as f:
        records=list(csv.DictReader(f))
    counts=Counter(r['summary_rejection'] for r in records)
    wrong=[r for r in records if r['status_and_action_ok']=='False']
    assert len(wrong)==13 and sum(r['summary_rejection']!='' for r in wrong)==6
    assert all(float(r['RSS_growth_pct']) in (14.9,15,15.1) or r['load_1m']=='4.01' for r in wrong)
    report.extend(['','## 原测试集 1.7B E3 Q8 失分','',
        '工具计划正确 393 题，严格通过 357 题。差额中仅摘要不通过 23 题，仅状态和动作错误 7 题，三项均错 6 题。13 个状态错误中，11 个涉及 RSS 增幅 14.9% 至 15.1%，2 个涉及负载 4.01。日志只能定位现象，不能直接判定内部推理过程。','',
        f"按评分器首个拒绝条件归类，摘要百分比 {counts['percent']}，信息覆盖 {counts['coverage']}，超长 {counts['length']}，功率 {counts['watt']}，温度 {counts['temperature']}。例如 idx 59 实际 RSS 增幅约 52.31%，输出 60%。idx 177 最高读数 48.2°C，摘要声称低于 48.8°C，数学上成立但上界并非读数，原规则拒绝。争议题保留原分，不据此普遍放宽阈值。",'',
        '## Jetson 现场探针','',
        '1.7B E3 Q8、独立端口，使用项目 Agent 与 JetsonTelemetry。每组 5 次，命中要求实际读到目标工具且状态与预设一致。对照与 Agent 顺序采集，时长不同。表中功率按总能量除以总时长，包含人为负载与系统底耗。不能视为 Agent 独立功耗或 400 题严格成功率。','',
        '|场景|负载验证 /5|有效且命中 /5|对照 W|Agent 期间 W|平均秒|','|---|---:|---:|---:|---:|'])
    live=lines(BASE/'live.jsonl')
    assert len(live)==30
    for kind in ['healthy','down','cpu','rss','idle_gpu','gpu']:
        data=[r for r in live if r['kind']==kind]
        assert sorted(r['run'] for r in data)==list(range(5))
        def power(k):
            return 1000*sum(r[k]['board_j'] for r in data)/sum(r[k]['wall_ms'] for r in data)
        valid=sum(r['fixture_ok'] for r in data)
        hits=sum(r['fixture_ok'] and r['hit'] for r in data)
        report.append(f"|{kind}|{valid}|{hits}|{power('control'):.2f}|{power('agent'):.2f}|{mean(r['agent']['wall_ms'] for r in data)/1000:.2f}|")
    report.extend(['','healthy 为本机独立 HTTP 200 响应，down 为端口未监听导致连接拒绝。cpu 使用单核忙进程，rss 使用限时增长进程，gpu 使用 20 秒内退出的 CUDA 工作负载，idle_gpu 不注入负载。现场仅测单项诊断。首次运行因探针脚本变量重名中断，排除其两条记录，修复后从头完整运行。','',
        '复核命令为 `./n12 python analysis/conditional_and_live_report.py`。'])
    return "\n".join(report)+"\n"


def artifacts():
    details = failures(lines(MODELS['17-e3-q8']/'predictions.jsonl'))
    output = final()
    return {'failures.csv': details, 'blind_results.json': json.dumps(output,indent=2)+'\n',
            'supplement.md': supplemental(output,details)}


if __name__=='__main__':
    for name, body in artifacts().items():
        (BASE/name).write_bytes(body.encode())
