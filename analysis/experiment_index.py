"""Single offline source for v6 deployment comparisons. No model or network calls."""
import argparse
import csv
import io
import itertools
import energy_analysis
import precision_study
import sys
import experiment_details as details
import size_metrics as sizes
import conditional_and_live_report
import balanced_lora_report
import math
import random
from collections import defaultdict
from statistics import mean, stdev
from weighted_report import DATA, ROOT, BOARD, FT, read, lines, digest, audit_row, _aggregate, sample_f1
from weighted_metrics import RUNS

OUT=ROOT/'results/closure'
FOLLOW=ROOT/'results/follow-80G4wjLA/orin'
EXTRA={'0.6B E3 Q8':'06-lora-q8','1.7B E3 Q4':'17-lora-q4','1.7B E3 Q8':'17-lora-q8'}
REPS={'17-e0-q4':'1.7B E0 Q4','17-e3-q4':'1.7B E3 Q4','17-e3-q8':'1.7B E3 Q8'}
REPS.update({k:sizes.LABELS[k] for k in sizes.REPEATED})
TEST=DATA/'v6/test.jsonl'
NBOOT=10000

def require(ok,label):
    if not ok:
        raise ValueError(label)

def encode(rows):
    stream=io.StringIO()
    w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return stream.getvalue()

def sources():
    for size,run in RUNS.items():
        for method,key in [('Minimal','base'),('Neither','prompt'),('E0','lora')]:
            yield 'Jetson',f'{size} {method} Q4', BOARD/f"{size}-{'neither' if key=='prompt' else key}"/'predictions.jsonl',None
            yield 'Frigg',f'{size} {method} BF16',ROOT/'results'/run/f'logs/eval_predictions_{key}.jsonl',key
    for label,folder in EXTRA.items():
        yield 'Jetson',label,FOLLOW/folder/'predictions.jsonl',None

    for q in (4,8):
        yield 'Jetson',f'1.7B E4 Q{q}',details.E4/f'17-e4-q{q}/predictions.jsonl',None


    for name in sizes.ADDED:
        yield 'Jetson',sizes.LABELS[name],sizes.DIR/'test'/name/'predictions.jsonl',None


# Align saved predictions with the frozen cases before computing paired differences.
def read_run(platform,label,path,key,cases):
    rows=lines(path)
    require(len(rows)==len(cases)==400 and all((r['case_id'],r['group_id'])==(c['case_id'],c['group_id'])
            for r,c in zip(rows,cases)),f'{label}: cases')
    good=sum(r['e2e_strict_ok'] for r in rows)
    prompt=FT/'prompts'/('neither.md' if 'Neither' in label else 'base.md')
    folder=path.parent
    # Jetson logs whole-board energy per request. Frigg logs GPU energy for batched inference.
    if platform=='Jetson':
        report=folder/'summary.json'
        meta=read(folder/'metadata.json')
        require(meta['data_sha256']==digest(TEST) and meta['system_sha256']==digest(prompt)
                and meta['rail']=='VDD_IN' and meta['cache'] and meta['split']=='test',label)
        if folder.parent==sizes.DIR/'test':
            require(meta['model_sha256']==sizes.model_digest(folder.name) and
                    meta['profile']=='lora' and meta['paced'] and meta['warm_val'], label)
        prompt_text=prompt.read_text()
        for i,(c,r) in enumerate(zip(cases,rows)):
            audit_row(c,i,prompt_text,r)
        s=read(report)
        joules=sum(r['board_j'] for r in rows)
        sec=mean(r['wall_ms'] for r in rows)/1000
        require(math.isclose(s['board_j_per_query'],joules/400) and
                math.isclose(s['board_j_per_success'],joules/good) and
                math.isclose(s['strict_success'],good/400) and math.isclose(s['wall_ms'],sec*1000),label)
        watts=joules/(400*sec)
        scope='VDD_IN_single'
    else:
        report=folder/'eval_summary.json'
        s=read(report)
        p=s['profiles'][key]
        require(s['dataset_sha256']==digest(TEST) and s['config']['eval_batch_size']==16 and
                p['system_prompt_sha256']==digest(prompt) and p['strict_success_count']==good and
                _aggregate(rows)==p['overall'],label)
        joules=p['energy']['energy_j']
        require(abs(p['joules_per_strict_success']-joules/good)<.001,label)
        sec=mean(r['total_latency_ms'] for r in rows)/1000
        watts=p['energy']['avg_power_w']
        scope='GPU_batch16'
    score=dict(platform=platform,scope=scope,model=label,n=400,strict_count=good,
               strict_fraction=good/400,conditional_strict=mean(r['e2e_strict_ok'] for r in rows if r['query_type']=='conditional'),
               sample_f1=mean(map(sample_f1,rows)),plan=mean(r['plan_ok'] for r in rows),
               diagnosis_macro_f1=_aggregate(rows)['diagnosis_macro_f1'],mean_w=watts,
               seconds_per_query=sec,total_j=joules,j_per_query=joules/400,j_per_success=joules/good,
               predictions=str(path.relative_to(ROOT)),summary=str(report.relative_to(ROOT)),
               predictions_sha256=digest(path),summary_sha256=digest(report))
    return score,rows

def draws_for(cases,expected=52):
    # Resample scenario groups together and reuse the same draws for every model.
    groups=defaultdict(list)
    for i,c in enumerate(cases):
        groups[c['group_id']].append(i)
    chunks=list(groups.values())
    require(len(chunks)==expected,f'expected {expected} groups')
    rng=random.Random(42)
    return chunks,[rng.choices(range(len(chunks)),k=len(chunks)) for _ in range(NBOOT)]

# Recompute ratios from resampled totals. Scenario groups need not have equal numbers of cases.
def samples(rows,chunks,draws,board):
    def values(fn):
        sums=[sum(fn(rows[i]) for i in chunk) for chunk in chunks]
        return [sum(map(sums.__getitem__,d)) for d in draws]
    n=values(lambda r:1)
    ok=values(lambda r:r['e2e_strict_ok'])
    ms=values(lambda r:r['wall_ms' if board else 'total_latency_ms'])
    result={'strict_pp':[100*x/y for x,y in zip(ok,n)],'seconds_per_query':[x/y/1000 for x,y in zip(ms,n)]}
    if board:
        energy=values(lambda r:r['board_j'])
        result.update(j_per_query=[x/y for x,y in zip(energy,n)],
                      j_per_success=[x/y if y else None for x,y in zip(energy,ok)])
    return result

def differences(platform,a,b):
    # Every reported change is left minus right. A negative energy change means a saving.
    left,x,dx=a
    right,y,dy=b
    delta=[int(i['e2e_strict_ok'])-int(j['e2e_strict_ok']) for i,j in zip(x,y,strict=True)]
    result=dict(platform=platform,left=left['model'],right=right['model'],wins=delta.count(1),losses=delta.count(-1))
    for k in ['strict_pp','seconds_per_query','j_per_query','j_per_success']+(['pair_pp'] if 'pair_pp' in dx else []):
        point=100*mean(delta) if k=='strict_pp' else left[k]-right[k]
        # Drop undefined ratios in pairs, then take empirical 2.5% and 97.5% quantiles of the differences.
        d=sorted(u-v for u,v in zip(dx.get(k,[]),dy.get(k,[])) if u is not None and v is not None)
        result[k]=point
        result[k+'_low']=d[math.ceil(len(d)*.025)-1] if d else ''
        result[k+'_high']=d[math.ceil(len(d)*.975)-1] if d else ''
        result[k+'_valid']=len(d)
    return result


def conditional_pairs(general):
    """Sample whole stop/continue pairs together, never mixing question sets."""
    for split in ('closure','e4-confirmation'):
        items=[r for r in general if r['dataset']==split]
        runs={}
        for record in items:
            rows=lines(ROOT/record['source'])
            ids=[(r['case_id'],r['group_id'],r['server_turns'][0]['prompt_sha256']) for r in rows]
            if not runs:
                reference=ids
                chunks,draws=draws_for(rows,100)
                require(all(len(g)==2 for g in chunks),split)
            require(ids==reference,record['source'])
            paired=[int(all(rows[i]['e2e_strict_ok'] for i in g)) for g in chunks]
            require(sum(paired)==record['pair_strict_count'],record['model'])
            dist=samples(rows,chunks,draws,True)
            dist['pair_pp']=[sum(map(paired.__getitem__,d)) for d in draws]
            runs[record['model']]=(dict(record,pair_pp=sum(paired)),rows,dist)
        for right,left in itertools.combinations(runs,2):
            if (right,left) in KEY:
                left,right=right,left
            yield dict(dataset=split,**differences('Jetson',runs[left],runs[right]))

def repeats(cases):
    cfg=read(OUT/'freeze.json')
    ids=cfg['repeat']
    require(len(set(ids))==40 and all(sum(cases[i]['query_type']==k for i in ids)==10
            for k in ['conditional','parallel','single','no_tool']),'repeat design')
    raw=[]
    summary=[]
    for prefix,label in REPS.items():
        source=next(path for platform,name,path,key in sources() if name==label)
        sha=read(source.parent/'metadata.json')['model_sha256']
        blocks=[]
        for i in range(cfg['rounds']):
            file=(sizes.DIR/'repeat' if prefix in sizes.REPEATED else OUT)/f'{prefix}-repeat-{i}.jsonl'
            if not file.exists():
                continue
            block=lines(file)
            require(len(block)==40,file)
            for idx,r in zip(ids,block):
                require(r['idx']==idx and r['model_sha256']==sha and r['system_sha256']==digest(FT/'prompts/base.md'),file)
                audit_row(cases[idx],idx,(FT/'prompts/base.md').read_text(),r)
            total=sum(r['board_j'] for r in block)
            seconds=sum(r['wall_ms'] for r in block)/1000
            count=sum(r['e2e_strict_ok'] for r in block)
            blocks.append(dict(model=label,round=i+1,n=len(block),strict_count=count,mean_w=total/seconds,
                               seconds_per_query=seconds/40,j_per_query=total/40,j_per_success=total/count,
                               source=str(file.relative_to(ROOT))))
        raw.extend(blocks)
        require(len(blocks)==3, f'{label}: expected all three 40-query measurements')
        for k in ['mean_w','seconds_per_query','j_per_query','j_per_success','strict_count']:
            vals=[r[k] for r in blocks]
            summary.append(dict(model=label,metric=k,mean=mean(vals),sd=stdev(vals),minimum=min(vals),
                                    maximum=max(vals),cv_pct=100*stdev(vals)/mean(vals)))
    require(len(raw)==3*len(REPS) and len(summary)==5*len(REPS),'incomplete repeat metrics')
    return raw,summary

def render(scores,pairs,spread,inventory):
    md=['# N12 实验总表','',
        '本页由原始结果生成。更新用 `./n12 report`，交付前运行 `./n12 verify-report` 检查手改、漏行和源数据变化。','',
        '**[完整 4-bit 与 8-bit 对照](8bit.md)** · [30 组全指标](precision.csv) · [14 组条件确认](precision_condition.csv)','',
        '以下为原实验批次，保留早期 8-bit 记录以便复核。全量复测单独配对，不与早期记录合并。','',
        '[4-bit 主对照](4bit.md) · [部署概览与精度覆盖](overview.md) · [按题型能耗](by_task.csv) · [匹配轨迹](matched_precision.csv)','',
        '[主表 CSV](metrics.csv) · [全部同平台配对区间](paired.csv) · [复测逐轮数据](rounds.csv) · [轮间波动](spread.csv)','',
        *inventory,
        'v6 固定 400 题。成功要求计划和最终诊断全部通过。J/题为总焦耳除以 400，J/成功为同一总焦耳除以严格通过数，含失败耗电。Minimal 为短提示，Neither 为选定长提示，E0 为原加权 LoRA，E3 为成对训练加分支加权，E4 进一步调整条件数据与摘要目标。','']
    for platform,scope in [('Jetson','15 W，VDD_IN 整板，单请求，含工具回放，排除预热与冷却'),('Frigg','GPU，批量 16，秒数为题目参与的批量生成时间，不与整板能耗或延迟直接比较')]:
        md.extend([f'## {platform} · {scope}','','|模型与方案|通过|成功率|条件成功率|平均 W|秒/题|J/题|J/成功|',
                   '|---|---:|---:|---:|---:|---:|---:|---:|'])
        for x in scores:
            if x['platform']==platform:
                md.append(f"|[{x['model']}](../../{x['summary']})|{x['strict_count']}/400|{x['strict_fraction']:.2%}|{x['conditional_strict']:.2%}|{x['mean_w']:.2f}|{x['seconds_per_query']:.3f}|{x['j_per_query']:.2f}|{x['j_per_success']:.2f}|")
        md.append('')
    md.extend(['## Jetson 配对差值与 95% 区间','',
        '左减右。按 52 个场景组配对重采样 10,000 次，种子 42，取百分位区间。J/成功在每次重采样内重新求比值。仅反映场景组成变化，不涵盖训练种子或硬件重复性。区间跨零不能证明等效。未校正多重比较。','',
        '|左 vs 右|新增 / 丢失|成功率差 pp|秒/题差|J/题差|J/成功差|','|---|---:|---:|---:|---:|---:|'])
    for p in pairs:
        if p['platform']=='Jetson' and (p['left'],p['right']) in KEY:
            def cell(k):
                return f"{p[k]:+.2f} [{p[k+'_low']:+.2f}, {p[k+'_high']:+.2f}]"
            md.append(f"|{p['left']} vs {p['right']}|{p['wins']} / {p['losses']}|"+'|'.join(cell(k) for k in ['strict_pp','seconds_per_query','j_per_query','j_per_success'])+'|')
    md.extend(['','完整 CSV 含所有同平台对照。Frigg 仅有整轮 GPU 积分，未提供逐题能耗区间。分母为零的重采样不计入对应比值，valid 列给出有效次数。','',
        '## Jetson 重复测量','',
        '原测试集按题型各抽 10 题，固定次序，每轮预热，单模型连续三轮。均值 ± 轮间样本标准差 [最小值, 最大值]。功率按总焦耳除以请求总秒数。与 400 题主表分开统计。独立端口，4B 运行时临时释放原服务。未覆盖冷启动、跨天或多设备波动。','',
        '|模型|平均 W|秒/题|J/题|J/成功|','|---|---:|---:|---:|---:|'])
    for label in REPS.values():
        entries=[p for p in spread if p['model']==label and p['metric']!='strict_count']
        if entries:
            md.append(f'|{label}|'+ '|'.join(f"{s['mean']:.3f} ± {s['sd']:.3f} [{s['minimum']:.3f}, {s['maximum']:.3f}]" for s in entries)+'|')
        else:
            md.append(f'|{label}|待满三轮|—|—|—|')
    md.extend(['','复测仅用于估计这 40 道题的短期波动。每成功任务能耗随成功数改变，不能用子集排序替代 400 题部署结论。逐轮成功数见 rounds.csv。','',
        '## 专题与原始证据','',
        '[新条件集、错题与现场探针](supplement.md) · [训练和工作站](../../docs/reports/WEIGHTED_LORA.md) · [Jetson 九组](../../docs/reports/ORIN_WEIGHTED.md) · [E3 与泛化](../../docs/reports/E3_RESULTS.md) · [缓存](../../docs/reports/PROMPT_CACHE.md) · [历史 Prompt 实验](../../docs/reports/MAIN_METRICS.md)','',
        '[E4 逐项复核](../e4/README.md) · [E4 冻结设计](../e4/design.md)。主表和追加实验均从逐题日志生成。专题报告中的旧版 Prompt、泛化集、缓存小样本及训练耗电应按各自协议引用。'])
    return '\n'.join(md)+'\n'

KEY=[('0.6B E3 Q4','0.6B E0 Q4'),('0.6B E4 Q4','0.6B E3 Q4'),('0.6B E4 Q4','0.6B E0 Q4'),
     ('0.6B E4 Q8','0.6B E3 Q8'),('4B E3 Q4','4B E0 Q4'),
     ('4B E4 Q4','4B E3 Q4'),('4B E4 Q8','4B E4 Q4'),('1.7B E4 Q8','4B E4 Q8'),
     ('1.7B E4 Q4','4B E4 Q4'),('1.7B E4 Q8','0.6B E4 Q8'),('1.7B E4 Q8','1.7B E3 Q8'),('1.7B E4 Q4','1.7B E3 Q4'),
     ('1.7B E4 Q8','4B E0 Q4'),('1.7B E4 Q8','1.7B E4 Q4'),('1.7B E3 Q4','1.7B E0 Q4'),('1.7B E3 Q8','1.7B E3 Q4'),('1.7B E3 Q8','4B E0 Q4'),
     ('0.6B E3 Q8','0.6B E0 Q4'),('1.7B E3 Q4','4B E0 Q4')]

# Validate cross-table consistency before comparing or publishing the generated files.
def check_tables(scores,root=ROOT/'docs/reports'):
    # Match each method explicitly. Never search and replace an energy value in prose.
    docs={n:(root/n).read_text().splitlines() for n in
          ['WEIGHTED_LORA.md','ORIN_WEIGHTED.md','N12_COMPARISON.md','E3_RESULTS.md']}
    def validate(name,prefix,width,expected):
        text=docs[name]
        if name=='N12_COMPARISON.md':
            section='## 板端功耗和能耗' if width==8 else '## Frigg 批量测试'
            text='\n'.join(text).split(section,1)[1].split('\n## ',1)[0].splitlines()
        matches=[line.strip('|').split('|') for line in text
                 if line.startswith(prefix) and line.count('|')==width+1]
        require(len(matches)==1,f'{name}: missing or duplicate {prefix}')
        for col,value in expected.items():
            require(matches[0][col]==value,
                    f"{name}: {prefix} column {col+1} has {matches[0][col]}, expected {value}")
    for s in scores:
        size,method,precision=s['model'].split()
        if method=='E4' or (method=='E3' and s['model'] not in EXTRA):
            continue  # Later controls have no row in the historical E3_RESULTS report.
        public={'Minimal':'Base','Neither':'Prompt','E0':'LoRA','E3':'E3'}[method]
        j=f"{s['j_per_query']:.2f}"
        u=f"{s['j_per_success']:.2f}"
        rate=f"{s['strict_fraction']:.2%}"
        count=str(s['strict_count'])
        legacy=f"|{size} {public}|"
        if s['platform']=='Frigg':
            short='LoRA + Minimal' if method=='E0' else method
            validate('WEIGHTED_LORA.md',f"|{size}|[{short}](",10,{6:f"{rate} ({count})",8:j,9:u})
            validate('N12_COMPARISON.md',legacy,11,{1:rate,8:j,9:u})
        else:
            if method!='E3':
                validate('ORIN_WEIGHTED.md',f"|{size}|[{public}](",13,{6:f"{rate} ({count})",10:j,11:u})
                validate('N12_COMPARISON.md',legacy,8,{1:count,5:j,6:u})
            if method in ('E0','E3'):
                validate('E3_RESULTS.md',f"|{s['model']}|",6,
                         {1:str(round(100*s['conditional_strict'])),2:rate,4:j,5:u})

def build():
    cases=lines(TEST)
    chunks,draws=draws_for(cases)
    runs=defaultdict(dict)
    scores=[]
    for platform,label,path,key in sources():
        score,rows=read_run(platform,label,path,key,cases)
        scores.append(score)
        runs[platform][label]=(score,rows,samples(rows,chunks,draws,platform=='Jetson'))
    require(len(runs['Jetson'])==14+len(sizes.ADDED) and len(runs['Frigg'])==9,'run count')
    check_tables(scores)
    pairs=[]
    for platform,index in runs.items():
        for left,right in itertools.combinations(index,2):
            if (left,right) in KEY:
                left,right=right,left
            pairs.append(differences(platform,index[right],index[left]))
    raw,spread=repeats(cases)
    require(len(pairs)==math.comb(14+len(sizes.ADDED),2)+36,'pair count')
    general=list(details.summarize_generalization())
    training=list(details.training())
    training_j = {r['model']: read(ROOT/r['source'])['energy']['overall']['energy_j'] for r in training}
    live=list(details.live())
    cache=list(sizes.cache())
    thermal=list(sizes.thermals())
    truth={r['case_id']:r for r in cases}
    errors=[details.error_counts('v6',platform,label,rows,truth)
            for platform,group in runs.items() for label,(_,rows,_) in group.items()]
    for split,platform,label,gold,path in details.generalization():
        errors.append(details.error_counts(split,platform,label,lines(path),details.indexed(gold)))
    board = runs["Jetson"]
    condition_deltas = list(conditional_pairs(general))
    controls = {sizes.LABELS[name] for name in sizes.SMALL_Q4}
    def first_inputs(label):
        return [r["server_turns"][0]["prompt_sha256"] for r in board[label][1]]
    for label in controls:
        require(first_inputs(label) == first_inputs("0.6B E0 Q4"), f"{label}: initial inputs")
    paper_runs = {key:run for key,run in board.items() if key not in controls}
    contents=conditional_and_live_report.artifacts()
    contents.update({
        "4bit.md": energy_analysis.four_bit(board, general, training_j, pairs, condition_deltas),
        "../../docs/n12-energy.html": energy_analysis.calculator(
            (ROOT/'docs/n12-energy.html').read_text(), board, training_j),
        "by_task.csv": encode(list(energy_analysis.by_task(board))),
        # Keep the manuscript's precision study on its original cohort.
        "matched_precision.csv": encode(list(energy_analysis.matched_precision(paper_runs))),
    })
    for name,body in balanced_lora_report.artifacts().items():
        contents['../e4/'+name]=body
    contents.update({'metrics.csv':encode(scores),'paired.csv':encode(pairs),
                     'rounds.csv':encode(raw),'spread.csv':encode(spread),
                     'training.csv':encode(training),'generalization.csv':encode(general),
                     'conditional_paired.csv':encode(condition_deltas),
                     'errors.csv':encode(errors),'live.csv':encode(live),
                     'cache.csv':encode(cache),'thermal.csv':encode(thermal),
                     'README.md':render(scores,pairs,spread,details.inventory(general,training,live,cache))})
    contents.update(precision_study.artifacts(sys.modules[__name__],board,general,training_j,cases,chunks,draws))
    return contents


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Audit requires Python assertions')
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    # Both commands regenerate the tables in memory. Only the write path updates the archive.
    contents=build()
    for name,body in contents.items():
        path=OUT/name
        if args.check:
            require(path.exists() and path.read_bytes()==body.encode(),f'{path} differs. Run ./n12 report')
        else:
            path.write_bytes(body.encode())
    counts={k:len(list(csv.DictReader(io.StringIO(v)))) for k,v in contents.items() if k.endswith('.csv')}
    print(f"{'Verified' if args.check else 'Generated'} {len(contents)} files. See results/closure/README.md", counts)
