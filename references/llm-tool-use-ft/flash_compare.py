"""Recompute the paired Flash / weighted Q4 LoRA comparisons offline."""
import csv
import json
from collections import Counter, defaultdict
from conditional_report import ROOT, RESULTS, FT, read, error, stats
from plan import expected_batches

OUT = RESULTS/'flash-conditional'
sizes = ['0.6B','1.7B','4B']
flash = read(OUT/'predictions.jsonl')
assert len(flash)==300
report={}
cases=[]
for split,path in [('test','v6/test'),('holdout','conditional-v1/holdout')]:
    truth={k:r for k,r in read(FT/f'data/{path}.jsonl').items() if r['query_type']=='conditional'}
    models={'flash':{k:r for k,r in flash.items() if r['split']==split}}
    for size in sizes:
        if split=='test':
            source=RESULTS/f'orin-weighted-v6/{size}-lora/predictions.jsonl'
        elif size=='0.6B':
            source=ROOT/'eval/holdout-E0-q4.jsonl'
        else:
            source=OUT/f'qwen/{size}.jsonl'
        models[size]={k:r for k,r in read(source).items() if r['query_type']=='conditional'}
    comp=report[split]={}
    for model,pred in models.items():
        rec=comp[model]=stats(pred,truth)
        for follow in (True,False):
            sub=[r for k,r in pred.items() if (len(expected_batches(truth[k]))==2)==follow]
            rec['continue' if follow else 'stop']=dict(n=len(sub),plan=sum(r['plan_ok'] for r in sub),
                                                       strict=sum(r['e2e_strict_ok'] for r in sub))
        for flag in ['plan_ok','e2e_strict_ok']:
            rec[flag]=Counter(('both_pass' if r[flag] else 'flash_only') if flash[k][flag]
                              else ('qwen_only' if r[flag] else 'both_fail') for k,r in pred.items())
    for k,g in truth.items():
        item=dict(split=split,case_id=k,group=g['group_id'],question=g['messages'][1]['content'],
                  gold=json.dumps(g['expected_calls']),follow=len(expected_batches(g))==2)
        for m,p in models.items():
            r=p[k]
            item[m]=error(r,g)
            item[m+'_calls']=json.dumps(r['turn_batches'])
            item[m+'_failure']=','.join(f for f in ['status_ok','action_ok','evidence_ok','summary_ok','strict_json_ok'] if not r[f])
            item[m+'_answer']=r['final_raw_output']
        cases.append(item)
    comp['all_plan_fail']=sum(all(not p[k]['plan_ok'] for p in models.values()) for k in truth)
    comp['all_strict_fail']=sum(all(not p[k]['e2e_strict_ok'] for p in models.values()) for k in truth)
trace=[a for r in flash.values() for a in r['api']]
report['api']=dict(calls=len(trace),models=Counter(t['model'] for t in trace),finish=Counter(t['finish'] for t in trace),
                   **{key:sum(t['usage'][key] for t in trace) for key in ['prompt_tokens','completion_tokens','prompt_cache_hit_tokens','prompt_cache_miss_tokens']})
(OUT/'comparison.json').write_text(json.dumps(report,indent=2))
with (OUT/'cases.csv').open('w',newline='',encoding='utf-8-sig') as f:
    writer=csv.DictWriter(f,fieldnames=list(cases[0]))
    writer.writeheader()
    writer.writerows(cases)
