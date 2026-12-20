"""Audit E3 board traces and compute energy amortization from raw, unrounded totals."""
import csv
import json
import math
from pathlib import Path
from weighted_report import BOARD, FT, ROOT, audit_row, digest, lines, read, payback
from conditional_report import stats, prompts, read as index

OUT=ROOT/'results/follow-80G4wjLA'
PREV=ROOT/'results/conditional-F95MKzQx'


def workstation():
    result={}
    for split,prefix,truth in [('val','','v6/val'),('holdout','holdout-','conditional-v1/holdout')]:
        cases=index(FT/f'data/{truth}.jsonl')
        group=result[split]={}
        ref=None
        for key in ['06-E0-q4','06-E3-bf16','06-E3-q4','06-E3-q8','17-E0-bf16','17-E0-q4','17-E3-bf16','17-E3-q4','17-E3-q8']:
            new=key.startswith('17') or key.endswith('q8')
            src=(OUT if new else PREV)/'eval'/(prefix+(key if new else key[3:]))
            rows=index(src.with_suffix('.jsonl'))
            if ref is None:
                ref=prompts(rows)
            assert ref==prompts(rows),key
            summary=read(src.with_suffix('.json'))
            group[key]=stats(rows,cases)
            group[key].update({k:summary[k] for k in ('bytes','seconds','j_per_request')})
            assert group[key]['strict']==round(summary['metrics']['e2e_strict_accuracy']*len(rows))
    old,new=[result['holdout'][f'17-{v}-q4'] for v in ('E0','E3')]
    result['select17']=(new['conditional']['strict']>old['conditional']['strict']
                        and new['pairs']['e2e_strict_ok']>old['pairs']['e2e_strict_ok']
                        and result['val']['17-E3-q4']['strict']>=result['val']['17-E0-q4']['strict'])
    (OUT/'workstation.json').write_text(json.dumps(result,indent=2))
    print('select17',result['select17'])


def board():
    gold=FT/'data/v6/test.jsonl'
    cases=lines(gold)
    system=FT/'prompts/base.md'
    hashes={Path(path).name:sha for sha,path in map(str.split,(OUT/'hashes.txt').read_text().splitlines())}
    report={}
    costs=[]
    for folder in sorted((OUT/'orin').glob('*-lora-q*')):
        if folder.name.endswith('-val') or not folder.is_dir():
            continue
        name=folder.name
        meta=read(folder/'metadata.json')
        assert meta['model_sha256']==hashes[name+'.gguf']
        assert meta['data_sha256']==digest(gold) and meta['system_sha256']==digest(system)
        assert meta['cache'] and meta['warm_val'] and meta['paced'] and meta['rail']=='VDD_IN'
        rows=lines(folder/'predictions.jsonl')
        assert len(rows)==len(cases)==400
        for i,(r,c) in enumerate(zip(rows,cases)):
            audit_row(c,i,system.read_text(),r)
        size='0.6B' if name.startswith('06') else '1.7B'
        baseline=BOARD/f'{size}-lora'
        assert prompts(index(folder/'predictions.jsonl'))==prompts(index(baseline/'predictions.jsonl'))
        temp=lines(folder.parent/f'{name}-thermal.jsonl')
        assert all(t['oc']==temp[0]['oc'] and t['tj']<70 for t in temp)
        s=read(folder/'summary.json')
        elapsed=sum(r['wall_ms'] for r in rows)/1000
        total=sum(r['board_j'] for r in rows)
        good=sum(r['e2e_strict_ok'] for r in rows)
        assert math.isclose(s['board_j_per_success'],total/good)
        assert math.isclose(s['board_j_per_query'],total/400)
        tr=read((PREV/'E3' if name.startswith('06') else OUT)/'train_energy_summary.json')['energy']['overall']
        report[name]=dict(**s,seconds=elapsed,p95_s=sorted(r['wall_ms'] for r in rows)[379]/1000,
            train_wh=tr['energy_wh'],peak_tj=max(t['tj'] for t in temp),min_mem_mib=min(t['available_mib'] for t in temp),
            swap_delta_mib=max(t['swap_mib'] for t in temp)-temp[0]['swap_mib'],
            tasks=stats(index(folder/'predictions.jsonl'),index(gold)))
        for ref in sorted(BOARD.glob('*/summary.json')):
            old=read(ref)
            q,u=old['board_j_per_query'],old['board_j_per_success']
            costs.append([name,ref.parent.name,good/400-old['strict_success'],q-total/400,
                          payback(tr['energy_j'],q,total/400),u-total/good,payback(tr['energy_j'],u,total/good)])
    (OUT/'board.json').write_text(json.dumps(report,indent=2))
    with (OUT/'payback.csv').open('w',newline='') as f:
        csv.writer(f).writerows([['model','reference','success_delta','saved_j_request','requests','saved_j_success','successes'],*costs])


if __name__=='__main__':
    workstation()
    if (OUT/'orin').is_dir():
        board()
