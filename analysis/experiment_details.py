"""Protocol-specific tables for the offline N12 index."""
import math
from collections import Counter, defaultdict
from statistics import mean

from weighted_report import DATA, ROOT, RUNS, digest, lines, read
import size_metrics as sizes
from conditional_report import stats, read as indexed, error
from plan import summary_matches

RESULTS = ROOT/'results'
EARLY = RESULTS/'conditional-F95MKzQx'
FOLLOW = RESULTS/'follow-80G4wjLA'
E4 = RESULTS/'e4'
OUT = RESULTS/'closure'


def source(path):
    return dict(source=str(path.relative_to(ROOT)), source_sha256=digest(path))


def training():
    folders = {f'{size} E0': RESULTS/run/'logs' for size,run in RUNS.items()}
    folders.update({f'0.6B E{i}': EARLY/f'E{i}' for i in (1,2,3)})
    folders.update({'1.7B E3': FOLLOW, '1.7B E4': E4,
                    '1.7B legacy v6': RESULTS/'n12-v6-5dt9VGV0/logs'})
    for run in ('06-e4','4b-e3','4b-e4'):
        folders[('0.6B' if run.startswith('06') else '4B')+' '+run[-2:].upper()] = sizes.DIR/'training'/run
    for model,folder in folders.items():
        path = folder/'train_energy_summary.json'
        t = read(path)
        scale = t['energy']['overall']
        assert math.isclose(scale['energy_wh']*3600,scale['energy_j'],abs_tol=.1)
        h = t['hyperparams']
        yield dict(platform='Frigg',model=model,gpu=t['gpu_name'],
                   conversations=t['train_data_stats']['conversations'],
                   best_step=int(t['best_checkpoint'].split('-')[-1]),
                   rank=h['lora_r'],alpha=h['lora_alpha'],lr=h['lr'],epochs=h['epochs'],
                   seconds=scale['duration_s'],gpu_wh=scale['energy_wh'],**source(path))


def generalization():
    holdout = DATA/'conditional-v1/holdout.jsonl'
    for method in ('E0','E1','E2','E3'):
        for precision in ('bf16','q4'):
            yield 'conditional-v1','Frigg',f'0.6B {method} {precision.upper()}',holdout,EARLY/f'eval/holdout-{method}-{precision}.jsonl'
    for folder,keys in [(FOLLOW,['06-E3-q8','17-E0-bf16','17-E0-q4','17-E3-bf16','17-E3-q4','17-E3-q8']),
                        (E4,['17-E4-q4','17-E4-q8'])]:
        for k in keys:
            size,method,precision = k.split('-')
            label = ('0.6B' if size=='06' else '1.7B')+f' {method} {precision.upper()}'
            yield 'conditional-v1','Frigg',label,holdout,folder/f'eval/holdout-{k}.jsonl'
    for size in ('1.7B','4B'):
        yield 'conditional-v1-subset','Frigg',f'{size} E0 Q4',holdout,RESULTS/f'flash-conditional/qwen/{size}.jsonl'
    for d,key,n in [(OUT,'closure',3),(E4,'e4-confirmation',4)]:
        cfg = read(d/'freeze.json')
        assert len(set(cfg['models']))==n and digest(d/'blind.jsonl')==cfg['sha']
        for name in cfg['models']:
            yield key,'Jetson','1.7B '+name[3:].replace('-',' ').upper(),d/'blind.jsonl',d/f'{name}-blind.jsonl'


    for name in sizes.verify_design():
        yield 'e4-confirmation','Jetson',sizes.LABELS[name],sizes.BLIND,sizes.DIR/'confirmation'/f'{name}-blind.jsonl'


def summarize_generalization():
    for split,platform,model,gold,path in generalization():
        truth,pred = indexed(gold),indexed(path)
        if split=='conditional-v1-subset':
            truth={k:v for k,v in truth.items() if v['query_type']=='conditional'}
        s = stats(pred,truth)
        rows = [r for r in pred.values() if r['query_type']=='conditional']
        groups = defaultdict(list)
        for r in rows:
            case = truth[r['case_id']]
            assert r['group_id']==case['group_id'] and r['query_type']==case['query_type']
            groups[r['group_id']].append(len(case['expected_calls']))
        assert len(groups)==100 and all(sorted(v)==[1,2] for v in groups.values())
        assert s['parallel']['n']==(100 if split=='conditional-v1' else 0)
        if platform=='Frigg':
            assert s['strict']==round(len(pred)*read(path.with_suffix('.json'))['metrics']['e2e_strict_accuracy'])
        costs = dict(seconds_per_query='',j_per_query='',mean_w='',total_j='',j_per_success='')
        if platform=='Jetson':
            costs=sizes.blind_costs(path,truth,rows)
        yield dict(dataset=split,platform=platform,model=model,conditional_n=len(rows),
                   plan_count=s['conditional']['plan'],strict_count=s['conditional']['strict'],
                   strict_fraction=s['conditional']['strict']/len(rows),pair_n=len(groups),
                   pair_strict_count=s['pairs']['e2e_strict_ok'],
                   stop_pass=sum(r['e2e_strict_ok'] for r in rows if len(truth[r['case_id']]['expected_calls'])==1),
                   continue_pass=sum(r['e2e_strict_ok'] for r in rows if len(truth[r['case_id']]['expected_calls'])==2),
                   parallel_n=s['parallel']['n'],parallel_pass=s['parallel']['strict'] if s['parallel']['n'] else '',
                   dataset_sha256=digest(gold),**costs,**source(path))


def error_counts(split,platform,model,rows,truth):
    # Assign each failure one primary cause. Conditional cases also get a branch diagnosis.
    failures = Counter()
    branches = Counter()
    for r in rows:
        if r['e2e_strict_ok']:
            continue
        if r['query_type']=='conditional':
            branches[error(r,truth[r['case_id']])] += 1
        if not r['plan_ok']:
            failures['plan'] += 1
        elif not r['strict_json_ok'] or not r['evidence_ok']:
            failures['other'] += 1
        elif not (r['status_ok'] and r['action_ok']):
            failures['diagnosis_only' if r['summary_ok'] else 'diagnosis_and_summary'] += 1
        else:
            failures['other' if r['summary_ok'] else 'summary_only'] += 1
    return dict(dataset=split,platform=platform,model=model,n=len(rows),failed=sum(failures.values()),
                **{k:failures[k] for k in ['plan','summary_only','diagnosis_only','diagnosis_and_summary','other']},
                **{'conditional_'+k:branches[k] for k in ['none','first','rush','stop','extra','second','final']})


def live():
    yield from live_run(OUT/'live.jsonl','1.7B E3 Q8')
    for name in sizes.FIELD:
        yield from live_run(sizes.DIR/'live'/f'{name}-live.jsonl',sizes.LABELS[name],sizes.model_digest(name))


# Compare the independent fixture check with what the agent observed during the same trial.
def live_run(path,model,sha=None):
    records = lines(path)
    assert len(records)==30
    for kind,tool,status in [('healthy','get_service_health','healthy'),('down','get_service_health','service_unresponsive'),
                             ('cpu','get_top_processes','high_load'),('rss','get_process_memory_history','memory_growth'),
                             ('idle_gpu','get_gpu_and_power','healthy'),('gpu','get_gpu_and_power','high_load')]:
        rows = [r for r in records if r['kind']==kind]
        assert sorted(r['run'] for r in rows)==list(range(5))
        for r in rows:
            if sha:
                assert r['model_sha256']==sha
                if kind=='cpu':
                    # Later runs logged three control windows. The first protocol used one reading.
                    windows=r['control']['cpu_windows']
                    assert len(windows)==3 and min(windows)==r['control']['proc_stat_cpu_percent']
                    assert not r['fixture_ok'] or min(windows)>=80
            a = r['agent']
            observed = any(o['tool']==tool and o['ok'] for o in a['observations'])
            assert r['expected']==status and isinstance(r['fixture_ok'],bool)
            assert r['hit']==(observed and (a['diagnosis'] or {}).get('status')==status)
            for part in (a,r['control']):
                samples = part['power_samples_s_w']
                energy = sum((y-x)*(p+q)/2 for (x,p),(y,q) in zip(samples,samples[1:]))
                assert math.isclose(part['board_j'],energy) and energy>0
                assert math.isclose(part['wall_ms'],1000*(samples[-1][0]-samples[0][0]))
        def watts(key):
            return 1000*sum(r[key]['board_j'] for r in rows)/sum(r[key]['wall_ms'] for r in rows)
        valid = sum(r['fixture_ok'] for r in rows)
        hits = sum(r['fixture_ok'] and r['hit'] for r in rows)
        summary_hits = sum(r['fixture_ok'] and r['hit'] and summary_matches(
            {'source':'rule'},r['agent']['diagnosis'].get('summary',''),r['agent']['observations']) for r in rows)
        yield dict(model=model,scenario=kind,attempts=len(rows),valid=valid,valid_hits=hits,
                   valid_hits_with_summary=summary_hits,
                   hit_fraction_valid=hits/valid if valid else '',control_w=watts('control'),
                   agent_period_w=watts('agent'),seconds=mean(r['agent']['wall_ms'] for r in rows)/1000,
                   agent_j_per_attempt=mean(r['agent']['board_j'] for r in rows),
                   control_seconds=mean(r['control']['wall_ms'] for r in rows)/1000,
                   control_j=mean(r['control']['board_j'] for r in rows),
                   **source(path))


def inventory(general,training_rows,live_rows,cache):
    counts = Counter(r['dataset'] for r in general)
    valid = sum(r['valid'] for r in live_rows)
    jetson=14+len(sizes.ADDED)
    attempts=sum(r['attempts'] for r in live_rows)
    group_count=3+len(sizes.REPEATED)
    assert counts=={'conditional-v1':16,'conditional-v1-subset':2,'closure':3,'e4-confirmation':4+len(sizes.ADDED)+2}
    return [
        '## 数据覆盖与缺口','',
        '|数据入口|已有记录|缺口或适用范围|','|---|---|---|',
        f'|[v6 主表](metrics.csv)|Jetson {jetson} 组、Frigg 9 组，每组 400 题|E3、E4 主测试为 Jetson，Frigg 验证集单列|',
        f'|[同平台比较](paired.csv)|Jetson {math.comb(jetson,2)} 对、Frigg 36 对|Frigg 无逐题能耗区间|',
        f"|[训练记录](training.csv)|{len(training_rows)} 次，含 1 次历史 v6，GPU 总耗电含验证|同方案无多随机种子复训|",
        f"|[探索集 conditional-v1](generalization.csv)|Frigg {counts['conditional-v1']} 组，各 200 条件题和 100 并行题|已用于选模，不能当最终盲测|",
        '|[探索集条件子集](generalization.csv)|Frigg 1.7B、4B E0 Q4 各 200 题|与上行共用请求，1.7B 是另一次测量，不能当新题|',
        f"|[首次条件盲测 closure](generalization.csv)|Jetson {counts['closure']} 组，1.7B E0 Q4、E3 Q4/Q8|未覆盖 0.6B、4B 和 E4|",
        f"|[条件确认集 e4-confirmation](generalization.csv)|Jetson {counts['e4-confirmation']} 组，三个尺寸|跨尺寸数据为后续追加，沿用已知工具依赖|",
        f'|[失败分解](errors.csv) · [E3 Q8 专项明细](failures.csv)|主表 {jetson+9} 组及泛化 {len(general)} 组|前五类互斥，conditional 列仅拆分条件题失败|',
        f'|[重复测量](rounds.csv) · [波动](spread.csv)|{group_count} 组，各 3 轮，每轮 40 题|固定子集的短期波动|',
        f'|[现场探针](live.csv)|6 场景共 {attempts} 次，有效 {valid} 次|原 E3 1.7B CPU 对照与新协议不同|',
        '|[缓存对照](cache.csv) · [温度与内存](thermal.csv)|追加实验使用四道验证题，三种模式轮换三轮|框架返回不等于诊断正确，功率为整板读数|',
        '|[量化校准](../../docs/reports/IMATRIX_06.md) · [外部模型对照](../flash-conditional/comparison.json) · [Prompt 筛选](../../docs/reports/PROMPT_RESEARCH.md)|历史专题保留原始口径|仅索引，不纳入主表或统一重算|',
        '|[缓存专题](../../docs/reports/PROMPT_CACHE.md)|Agent 4 题、回放 8 题，各 3 轮、3 种模式|原始 Prompt v2 小样本，与追加的 LoRA 短提示分开|','',
        '两份 Jetson 条件集各有 100 个请求，每个请求包含应停与应继续两种观测。两题均严格通过才算成对成功。现场有效性沿用原始 fixture_ok，功率包含负载与系统底耗。','',
        *field_tables(live_rows,cache),
        '## Jetson 条件集结果','',
        '[同一条件集内的差值与 95% 区间](conditional_paired.csv)按 100 个请求配对重采样 10,000 次，左右模型共享抽样和首轮输入。strict_pp 按 200 题计算，pair_pp 按 100 对计算。新增和丢失均按单题计。','',
        '|数据集|配置|严格通过 /200|成对通过 /100|应停通过 /100|应继续通过 /100|秒/题|J/题|J/成功|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|',
        *(f"|{r['dataset']}|{r['model']}|{r['strict_count']}|{r['pair_strict_count']}|{r['stop_pass']}|{r['continue_pass']}|{r['seconds_per_query']:.2f}|{r['j_per_query']:.2f}|{r['j_per_success']:.2f}|" for r in general if r['platform']=='Jetson'),'']


def field_tables(live_rows,cache):
    yield '## 现场验证与缓存'
    yield ''
    yield '[追加实验设计](../sizes-v1/design.md)。原 1.7B E3 CPU 对照用进程生命周期均值，追加各组要求连续三个 1 秒窗口均达到 80%。旧 1.7B E4 现场运行在 18 条后中断，含一次空闲 GPU 未命中，[中断记录](../sizes-v1/live/interrupted-17-e4-q8.jsonl)不并入新完整轮。'
    yield ''
    yield '|模型|有效场景 /30|有效命中|其中摘要也通过|CPU 有效 /5|秒/次|Agent 期间 J/次|'
    yield '|---|---:|---:|---:|---:|---:|---:|'
    for label in dict.fromkeys(r['model'] for r in live_rows):
        rows=[r for r in live_rows if r['model']==label]
        n=sum(r['valid'] for r in rows)
        hits=sum(r['valid_hits'] for r in rows)
        with_summary=sum(r['valid_hits_with_summary'] for r in rows)
        cpu=next(r['valid'] for r in rows if r['scenario']=='cpu')
        yield f"|{label}|{n}|{hits}/{n}|{with_summary}|{cpu}|{mean(r['seconds'] for r in rows):.2f}|{mean(r['agent_j_per_attempt'] for r in rows):.2f}|"
    yield ''
    yield '现场命中只要求指定工具成功返回且诊断状态正确。另列原摘要检查作为补充。GPU 对照先于 Agent 读取，推理本身可能影响读数。'
    yield ''
    yield '下表比较关闭缓存与跨请求前缀复用。每种模式 12 题次。事件一致要求工具、参数、工具结果与最终文本匹配，忽略随机调用 ID。预填为实际处理的输入 token。缓存配置按启动脚本和文件归档，未逐行记录模型哈希；计划正确数见 CSV。'
    yield ''
    yield '|模型|秒/题 关→开|J/题 关→开|节能|预填 关→开|事件一致 /12|计划正确 关→开 /12|'
    yield '|---|---:|---:|---:|---:|---:|---:|'
    for r in cache:
        if r['mode']!='prefix':
            continue
        o=next(x for x in cache if x['model']==r['model'] and x['mode']=='off')
        yield (f"|{r['model']}|{o['seconds_per_query']:.2f}→{r['seconds_per_query']:.2f}|"
               f"{o['j_per_query']:.2f}→{r['j_per_query']:.2f}|{r['energy_saved_pct']:.1f}%|"
               f"{o['prefill']:.1f}→{r['prefill']:.1f}|{r['same_events_as_off']}|{o['plan_count']}→{r['plan_count']}|")
    yield ''
