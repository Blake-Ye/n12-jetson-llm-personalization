"""Protocol-specific tables for the offline N12 index."""
import math
from collections import Counter, defaultdict
from statistics import mean

from weighted_report import ROOT, FT, RUNS, digest, lines, read
from conditional_report import stats, read as indexed, error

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
    holdout = FT/'data/conditional-v1/holdout.jsonl'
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
        yield dict(dataset=split,platform=platform,model=model,conditional_n=len(rows),
                   plan_count=s['conditional']['plan'],strict_count=s['conditional']['strict'],
                   strict_fraction=s['conditional']['strict']/len(rows),pair_n=len(groups),
                   pair_strict_count=s['pairs']['e2e_strict_ok'],
                   stop_pass=sum(r['e2e_strict_ok'] for r in rows if len(truth[r['case_id']]['expected_calls'])==1),
                   continue_pass=sum(r['e2e_strict_ok'] for r in rows if len(truth[r['case_id']]['expected_calls'])==2),
                   parallel_n=s['parallel']['n'],parallel_pass=s['parallel']['strict'] if s['parallel']['n'] else '',
                   dataset_sha256=digest(gold),**source(path))


def error_counts(split,platform,model,rows,truth):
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
    path = OUT/'live.jsonl'
    records = lines(path)
    assert len(records)==30
    for kind,tool,status in [('healthy','get_service_health','healthy'),('down','get_service_health','service_unresponsive'),
                             ('cpu','get_top_processes','high_load'),('rss','get_process_memory_history','memory_growth'),
                             ('idle_gpu','get_gpu_and_power','healthy'),('gpu','get_gpu_and_power','high_load')]:
        rows = [r for r in records if r['kind']==kind]
        assert sorted(r['run'] for r in rows)==list(range(5))
        for r in rows:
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
        yield dict(model='1.7B E3 Q8',scenario=kind,attempts=len(rows),valid=valid,valid_hits=hits,
                   hit_fraction_valid=hits/valid if valid else '',control_w=watts('control'),
                   agent_period_w=watts('agent'),seconds=mean(r['agent']['wall_ms'] for r in rows)/1000,
                   **source(path))


def inventory(general,training_rows,live_rows):
    counts = Counter(r['dataset'] for r in general)
    valid = sum(r['valid'] for r in live_rows)
    cpu = next(r for r in live_rows if r['scenario']=='cpu')
    assert counts=={'conditional-v1':16,'conditional-v1-subset':2,'closure':3,'e4-confirmation':4}
    return [
        '## 数据覆盖与缺口','',
        '|数据入口|已有记录|缺口或适用范围|','|---|---|---|',
        '|[v6 主表](metrics.csv)|Jetson 14 组、Frigg 9 组，每组 400 题|E4 主测试仅 Jetson 1.7B Q4、Q8。Frigg 验证集不能替代测试集|',
        '|[同平台比较](paired.csv)|Jetson 91 对、Frigg 36 对|Frigg 无逐题能耗区间|',
        f"|[训练记录](training.csv)|{len(training_rows)} 次，含 1 次历史 v6，GPU 总耗电含验证|同方案无多随机种子复训|",
        f"|[探索集 conditional-v1](generalization.csv)|Frigg {counts['conditional-v1']} 组，各 200 条件题和 100 并行题|已用于选模，不能当最终盲测|",
        '|[探索集条件子集](generalization.csv)|Frigg 1.7B、4B E0 Q4 各 200 题|与上行共用请求，1.7B 是另一次测量，不能当新题|',
        f"|[首次条件盲测 closure](generalization.csv)|Jetson {counts['closure']} 组，1.7B E0 Q4、E3 Q4/Q8|未覆盖 0.6B、4B 和 E4|",
        f"|[条件确认集 e4-confirmation](generalization.csv)|Jetson {counts['e4-confirmation']} 组，1.7B E3/E4 各 Q4、Q8|未覆盖其他尺寸和新工具依赖|",
        '|[失败分解](errors.csv) · [E3 Q8 专项明细](failures.csv)|主表 23 组及泛化 25 组|前五类互斥，conditional 列仅拆分条件题失败，不重复加总|',
        '|[重复测量](rounds.csv) · [波动](spread.csv)|E0 Q4、E3 Q4/Q8 各 3 轮，每轮 40 题|缺 E4 Q4/Q8 同协议复测，单轮数据无法估计轮间波动|',
        f"|[现场探针](live.csv)|1.7B E3 Q8，6 场景共 30 次，有效 {valid} 次|CPU 对照有效 {cpu['valid']}/5，有效命中 {cpu['valid_hits']}/{cpu['valid']}。缺 E4 Q8 现场记录|",
        '|[量化校准](../../IMATRIX_06.md) · [外部模型对照](../flash-conditional/comparison.json) · [Prompt 筛选](../../PROMPT_RESEARCH.md)|历史专题保留原始口径|仅索引，不纳入主表或统一重算|',
        '|[缓存专题](../../PROMPT_CACHE.md)|Agent 4 题、回放 8 题，各 3 轮、3 种模式|独立小样本，未测 E4 的缓存消融，仅链接历史报告|','',
        '两份 Jetson 条件集各有 100 个请求，每个请求包含应停与应继续两种观测。两题均严格通过才算成对成功。仅在同一数据集内横向比较。现场有效性沿用原始 fixture_ok，功率包含负载与系统底耗。','',
        '## Jetson 条件集结果','',
        '|数据集|配置|严格通过 /200|成对通过 /100|应停通过 /100|应继续通过 /100|',
        '|---|---|---:|---:|---:|---:|',
        *(f"|{r['dataset']}|{r['model']}|{r['strict_count']}|{r['pair_strict_count']}|{r['stop_pass']}|{r['continue_pass']}|" for r in general if r['platform']=='Jetson'),'']
