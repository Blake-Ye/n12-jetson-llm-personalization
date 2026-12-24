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
        '## Coverage / 数据范围','',
        '|Data / 数据|Runs / 记录|Scope / 范围|','|---|---|---|',
        f'|[v6](metrics.csv)|Jetson {jetson}, Frigg 9|400 cases each / 每组 400 题|',
        f'|[Pairs / 配对](paired.csv)|Jetson {math.comb(jetson,2)}, Frigg 36|Within platform / 同平台比较|',
        f'|[Training / 训练](training.csv)|{len(training_rows)} runs / 次|GPU energy includes validation. One run per configuration. / GPU 能耗包含验证，每种配置仅训练一次。|',
        f"|[conditional-v1](generalization.csv)|Frigg {counts['conditional-v1']} × (200 + 100)|Conditional and parallel cases used for selection / 选模用条件题和并行题|",
        '|[Subset / 条件子集](generalization.csv)|Frigg 1.7B, 4B E0 Q4 × 200|Reused questions / 沿用上述条件题|',
        f"|[closure](generalization.csv)|Jetson {counts['closure']}|First blind set / 首次盲测：1.7B E0 Q4, E3 Q4/Q8|",
        f"|[e4-confirmation](generalization.csv)|Jetson {counts['e4-confirmation']}|Known dependencies across three sizes / 三个尺寸，已知工具依赖|",
        f'|[Errors / 错误](errors.csv) · [E3 Q8](failures.csv)|{jetson+9} + {len(general)}|Main and generalization runs / 主测与泛化，前五类错误互斥|',
        f'|[Repeats / 复测](rounds.csv) · [Spread / 波动](spread.csv)|{group_count} × 3 × 40|Fixed cases / 固定题目|',
        f'|[Live / 现场](live.csv)|{valid}/{attempts} valid / 有效|6 conditions / 六种条件|',
        '|[Cache / 缓存](cache.csv) · [Thermals / 温度](thermal.csv)|4 cases × 3 modes × 3 runs|Additional runs / 追加实验|',
        '|[Calibration / 校准](../../docs/reports/IMATRIX_06.md) · [External control / 外部对照](../flash-conditional/comparison.json) · [Prompt](../../docs/reports/PROMPT_RESEARCH.md)|Historical / 历史|Outside the main table / 未纳入主表|',
        '|[Earlier cache study / 早期缓存实验](../../docs/reports/PROMPT_CACHE.md)|Agent 4, replay 8|Prompt v2, 3 modes × 3 runs / 三种模式各三轮|','',
        *field_tables(live_rows,cache),
        '## Jetson · Conditional cases / 条件题','',
        'Each set contains 100 questions with two observations each: stop or continue. Both must pass for pair credit. [Paired intervals](conditional_paired.csv) use 10,000 draws of whole pairs within each set.','',
        '每个集合含 100 个问题，每题各有应停和应继续两种观测。两题均严格通过才算一对通过。[配对区间](conditional_paired.csv)在各集合内按整对重采样 10,000 次。','',
        '|Set / 集合|Model / 配置|Strict /200 通过|Pairs /100 成对|Stop /100 应停|Continue /100 应继续|s/query 秒/题|J/query 焦耳/题|J/success 焦耳/成功|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|',
        *(f"|{r['dataset']}|{r['model']}|{r['strict_count']}|{r['pair_strict_count']}|{r['stop_pass']}|{r['continue_pass']}|{r['seconds_per_query']:.2f}|{r['j_per_query']:.2f}|{r['j_per_success']:.2f}|" for r in general if r['platform']=='Jetson'),'']


def field_tables(live_rows,cache):
    yield '## Live trials and caching / 现场试验与缓存'
    yield ''
    yield 'The original 1.7B Branch CPU control used lifetime mean load. [Later runs](../sizes-v1/design.md) required ≥80% in three consecutive one-second windows. An [interrupted run](../sizes-v1/live/interrupted-17-e4-q8.jsonl) of 18 trials is excluded.\n\n原 1.7B Branch 的 CPU 对照使用进程生命周期平均值。后续实验要求连续三个 1 秒窗口均达到 80%。另一次中断的 18 条记录未计入。'
    yield ''
    yield '|Model / 模型|Valid /30 有效|Hits / 命中|With summary / 摘要也通过|Valid CPU /5|s/trial 秒/次|Agent J/trial 焦耳/次|'
    yield '|---|---:|---:|---:|---:|---:|---:|'
    for label in dict.fromkeys(r['model'] for r in live_rows):
        rows=[r for r in live_rows if r['model']==label]
        n=sum(r['valid'] for r in rows)
        hits=sum(r['valid_hits'] for r in rows)
        with_summary=sum(r['valid_hits_with_summary'] for r in rows)
        cpu=next(r['valid'] for r in rows if r['scenario']=='cpu')
        yield f"|{label}|{n}|{hits}/{n}|{with_summary}|{cpu}|{mean(r['seconds'] for r in rows):.2f}|{mean(r['agent_j_per_attempt'] for r in rows):.2f}|"
    yield ''
    yield 'Validity follows `fixture_ok`. A hit requires the requested probe to succeed and the status to match. Power includes the workload and board baseline. GPU control readings precede inference, which can change utilization.\n\n有效性沿用 `fixture_ok`。命中要求指定探针成功且状态正确。整板功率包含负载和系统底耗。GPU 对照在推理前采集，推理本身可能影响读数。'
    yield ''
    yield 'Cache off → prefix reuse, 12 requests per mode. Event matching ignores random call IDs but checks calls, arguments, results and final text. Model hashes were not recorded per request.\n\n关闭缓存 → 前缀复用，每种模式 12 题次。事件匹配核对工具、参数、结果和最终文本，忽略随机调用编号。没有逐题记录模型哈希。'
    yield ''
    yield '|Model / 模型|s/query 秒/题|J/query 焦耳/题|Saving / 节能|Prefill / 预填|Matched /12 一致|Plan /12 计划正确|'
    yield '|---|---:|---:|---:|---:|---:|---:|'
    for r in cache:
        if r['mode']!='prefix':
            continue
        o=next(x for x in cache if x['model']==r['model'] and x['mode']=='off')
        yield (f"|{r['model']}|{o['seconds_per_query']:.2f}→{r['seconds_per_query']:.2f}|"
               f"{o['j_per_query']:.2f}→{r['j_per_query']:.2f}|{r['energy_saved_pct']:.1f}%|"
               f"{o['prefill']:.1f}→{r['prefill']:.1f}|{r['same_events_as_off']}|{o['plan_count']}→{r['plan_count']}|")
    yield ''
