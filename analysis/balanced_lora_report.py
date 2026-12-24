"""Regenerate E4 tables, replay decisions and check the board energy integrals."""
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from weighted_report import DATA, FT, ROOT, audit_row, digest, lines, read, sample_f1, _aggregate
from conditional_report import stats, prompts, read as indexed

OUT = ROOT/'results/e4'
OLD = ROOT/'results/follow-80G4wjLA'
SYSTEM = FT/'prompts/base.md'
TEST = DATA/'v6/test.jsonl'
BLIND = OUT/'blind.jsonl'


def verify_training():
    # Compare Branch and Balanced LoRA with the same backbone, hyperparameters and validation set.
    old, new = (read(d/'train_energy_summary.json') for d in [OLD, OUT])
    freeze = read(OUT/'freeze.json')
    assert digest(BLIND) == freeze['sha']
    assert old['hyperparams'] == new['hyperparams'] and old['model_id'] == new['model_id']
    assert new['dataset_sha256'] == freeze['training']
    for name, sha in freeze['training'].items():
        assert sha == digest(DATA/f'e4/{name}.jsonl')
    assert old['dataset_sha256']['val'] == new['dataset_sha256']['val']
    assert new['train_samples'] == 3000 and not new['train_data_stats']['truncated_turns']
    assert new['train_data_stats']['conversations'] == 1600
    best = max((m for m in new['val_epoch_metrics'] if 'eval_agent_score' in m),
               key=lambda m:m['eval_agent_score'])
    assert new['best_checkpoint'].endswith(f"checkpoint-{best['step']}")
    return dict(step=best['step'], val=best['eval_strict_success'],
                gpu_wh=new['energy']['overall']['energy_wh'],
                duration_s=new['energy']['overall']['duration_s'])


def board(e, q, blind):
    folder = OLD if e == 3 else OUT
    key = f'17-e{e}-q{q}'
    hashes = {Path(file).name:sha for sha,file in map(str.split,(folder/'hashes.txt').read_text().splitlines())}
    sha = hashes[f'17-lora-q{q}.gguf']
    gold = BLIND if blind else TEST
    if blind:
        path = OUT/f'{key}-blind.jsonl'
        thermal = OUT/f'{key}.thermal.jsonl'
    else:
        run = OLD/f'orin/17-lora-q{q}' if e == 3 else OUT/key
        path = run/'predictions.jsonl'
        thermal = OLD/f'orin/17-lora-q{q}-thermal.jsonl' if e == 3 else OUT/f'{key}-test.thermal.jsonl'
        meta = read(run/'metadata.json')
        assert meta['model_sha256'] == sha and meta['data_sha256'] == digest(TEST)
        assert meta['system_sha256'] == digest(SYSTEM) and meta['rail'] == 'VDD_IN'
        assert meta['cache'] and meta['warm_val'] and meta['paced'] and meta['profile']=='lora'
    rows = lines(path)
    cases = lines(gold)
    assert len(rows) == (200 if blind else 400)
    prompt = SYSTEM.read_text()
    for i,(c,r) in enumerate(zip(cases,rows,strict=True)):
        if blind:
            assert r['model_sha256']==sha and r['system_sha256']==digest(SYSTEM)
        assert r['group_id']==c['group_id'] and r['idx']==i
        audit_row(c,i,prompt,r)
    temp = lines(thermal)
    energy = sum(r['board_j'] for r in rows)
    report = stats(indexed(path),indexed(gold))
    report.update(seconds=mean(r['wall_ms'] for r in rows)/1000, j_query=energy/len(rows),
                  j_success=energy/report['strict'], plan=sum(r['plan_ok'] for r in rows),
                  sample_f1=mean(map(sample_f1,rows)), diagnosis_f1=_aggregate(rows)['diagnosis_macro_f1'],
                  peak_tj=max(t['tj'] for t in temp), min_ram=min(t['available_mib'] for t in temp),
                  peak_swap_delta=max(t['swap_mib'] for t in temp)-temp[0]['swap_mib'],
                  by_type=dict(Counter(r['query_type'] for r in rows if r['e2e_strict_ok'])),
                  summary_only=sum(r['plan_ok'] and r['strict_json_ok'] and r['evidence_ok'] and r['status_ok']
                                   and r['action_ok'] and not r['summary_ok'] for r in rows),
                  final_failures=dict(Counter(f"status={r['status_ok']},summary={r['summary_ok']}"
                       for r in rows if r['plan_ok'] and not r['e2e_strict_ok'])))
    if blind:
        report['branch'] = [sum(r['e2e_strict_ok'] for r in rows if r['expected_tool_count']==n) for n in (1,2)]
    return rows,report


def paired(a,b,blind):
    groups = defaultdict(list)
    for x,y in zip(a,b,strict=True):
        assert x['case_id']==y['case_id'] and x['group_id']==y['group_id']
        assert x['server_turns'][0]['prompt_sha256']==y['server_turns'][0]['prompt_sha256']
        groups[x['group_id']].append((x['e2e_strict_ok'],y['e2e_strict_ok']))
    # Confirmation scores whole pairs. The main test scores individual questions within groups.
    if blind:
        assert len(groups)==100 and all(len(v)==2 for v in groups.values())
        units = [(int(all(y for x,y in v))-int(all(x for x,y in v)),1) for v in groups.values()]
    else:
        units = [(sum(y-x for x,y in v),len(v)) for v in groups.values()]
    rng = random.Random(42)
    diffs = []
    for _ in range(10000):
        ds,ns = zip(*rng.choices(units,k=len(units)))
        diffs.append(100*sum(ds)/sum(ns))
    diffs.sort()
    return dict(delta_pp=100*sum(d for d,n in units)/sum(n for d,n in units),
                ci95=[diffs[249],diffs[9749]], groups=len(groups),
                gained=sum(d>0 for d,n in units), lost=sum(d<0 for d,n in units))


def workstation():
    result = {}
    for subset,file in [('',DATA/'v6/val.jsonl'),('holdout-',DATA/'conditional-v1/holdout.jsonl')]:
        truth = indexed(file)
        ref = None
        for e,folder in [(3,OLD),(4,OUT)]:
            for q in [4,8]:
                key = f'{subset}17-E{e}-q{q}'
                pred = indexed(folder/f'eval/{key}.jsonl')
                if ref is None:
                    ref = prompts(pred)
                assert ref == prompts(pred)
                result[key] = stats(pred,truth)
                assert result[key]['strict']==round(len(pred)*read(folder/f'eval/{key}.json')['metrics']['e2e_strict_accuracy'])
    return result


def artifacts():
    if not __debug__:
        raise RuntimeError('Run without -O')
    t = verify_training()
    data = dict(training=t,frigg=workstation())
    md = ['# Qwen3-1.7B · Balanced LoRA / 均衡训练结果','',
          '[Results / 总表](../closure/README.md) · [Design / 设计](design.md) · [Manifest / 清单](freeze.json) · [Training / 训练](train_energy_summary.json) · [Metrics / 指标](metrics.json)','',
          f"One RTX PRO 6000 run on Frigg selected checkpoint {t['step']}. GPU energy including validation: {t['gpu_wh']:.2f} Wh over {t['duration_s']/60:.1f} minutes.",'',
          f"Frigg 上单次训练选中第 {t['step']} 步。计入验证的 GPU 总能耗为 {t['gpu_wh']:.2f} Wh，时长 {t['duration_s']/60:.1f} 分钟。",'',
          'Balanced (E4) kept the Branch (E3) hyperparameters, validation set, scorer and 1,600-example budget. It replaced 400 conditional cases and standardized 410 teacher summaries. These changes were evaluated together.','',
          'Balanced（E4）沿用 Branch（E3）的超参数、验证集、评分器和 1,600 条训练规模。替换 400 条条件题，统一 410 条教师摘要，两项调整合并评估。','']
    for blind,title in [(True,'Jetson · Conditional pairs / 条件确认集'),(False,'Jetson · Main test / 主测试集')]:
        data['blind' if blind else 'test'] = group = {}
        tasks = ('Pairs 成对|Stop 应停|Continue 应继续' if blind else 'Single 单工具|Parallel 并行|Conditional 条件')
        md.extend(['## '+title,'','Task counts are out of 100. / 各分项满分为 100。','',
                   '|Model 配置|Plan 计划|Strict 通过|'+tasks+'|s/query 秒/题|J/query 焦耳/题|J/success 焦耳/成功|',
                   '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
        notes = []
        for q in (4,8):
            for e in (3,4):
                rows,r = board(e,q,blind)
                group[f'E{e}-Q{q}'] = r
                extra = [r['pairs']['e2e_strict_ok'],*r['branch']] if blind else [r['by_type'].get(k,0) for k in ['single','parallel','conditional']]
                md.append(f"|E{e} Q{q}|{r['plan']}/{r['total']}|{r['strict']}/{r['total']}|"+'|'.join(map(str,extra))+f"|{r['seconds']:.2f}|{r['j_query']:.2f}|{r['j_success']:.2f}|")
                if e==3:
                    baseline = rows
            group[f'Q{q}-comparison'] = c = paired(baseline,rows,blind)
            lo,hi = c['ci95']
            unit = 'pair success / 成对成功率' if blind else 'case success / 逐题成功率'
            notes.append(f"- Q{q} · Balanced − Branch ({unit}): {c['delta_pp']:+.2f} pp, 95% CI [{lo:+.2f}, {hi:+.2f}].")
        md.extend(['',*notes,''])
        if blind:
            md.extend(['|Model 配置|Premature calls 首轮提前调用|Early stop 提前停止|Extra 多查|Final error 计划正确但最终失败|',
                       '|---|---:|---:|---:|---:|'])
            for q in (4,8):
                for e in (3,4):
                    k = f'E{e}-Q{q}'
                    errors = group[k]['errors']
                    md.append('|'+k+'|'+'|'.join(str(errors[v]) for v in ('rush','stop','extra','final'))+'|')
            md.extend(['','Selected first errors. In `e4check-94-0`, GPU usage was 34.2%. Branch Q8 stopped after the first reading. Balanced Q8 requested temperature before seeing the GPU result.','',
                       '上表只列部分首错类型。`e4check-94-0` 的 GPU 利用率为 34.2%。Branch Q8 读取后停止，Balanced Q8 在看到 GPU 结果前就请求了温度。',''])
        else:
            md.extend(['|Model 配置|Sample-F1|Diagnosis 诊断 Macro-F1|Summary only 仅摘要失败|',
                       '|---|---:|---:|---:|'])
            for q in (4,8):
                for e in (3,4):
                    k = f'E{e}-Q{q}'
                    r = group[k]
                    n = r['summary_only']
                    md.append(f"|{k}|{r['sample_f1']:.2%}|{r['diagnosis_f1']:.2%}|{n}|")
            md.append('')
    md.extend(['Bootstrap intervals use 10,000 draws of question pairs or scenario groups (seed 42). They exclude training and hardware variation. Confirmation varies wording and readings for known dependencies. Main-test Branch results use historical board logs. Energy integrates VDD_IN without idle subtraction.','',
               '按请求对或原场景组重采样 10,000 次，种子 42。区间不涵盖训练和硬件波动。确认集沿用已知依赖，改变措辞和观测。Branch 主测使用历史板端记录。整板能耗对 VDD_IN 积分，不扣空闲功耗。','',
               '## Frigg · Exploratory set / 历史探索集','','|Model 配置|Validation 验证 /200|Conditional 条件 /200|Pairs 成对 /100|Parallel 并行 /100|','|---|---:|---:|---:|---:|'])
    for e in (3,4):
        for q in (4,8):
            k=f'17-E{e}-q{q}'
            v,h=data['frigg'][k],data['frigg']['holdout-'+k]
            md.append(f"|E{e} Q{q}|{v['strict']}|{h['conditional']['strict']}|{h['pairs']['e2e_strict_ok']}|{h['parallel']['strict']}|")
    md.extend(['','Check / 核验：`./n12 verify-report` · Regenerate / 重新生成：`./n12 python analysis/balanced_lora_report.py`'])
    return {'README.md': '\n'.join(md)+'\n', 'metrics.json': json.dumps(data,indent=2)+'\n'}


if __name__ == '__main__':
    for name, body in artifacts().items():
        (OUT/name).write_bytes(body.encode())
