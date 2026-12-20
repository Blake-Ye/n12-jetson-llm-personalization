"""Offline gold replay, then opt-in DeepSeek Flash conditional benchmark."""
import concurrent.futures as cf
import hashlib
import json
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path
import build as b
import conditional_data as c
from eval_sft import _case_steps

OUT = b.ROOT.parents[1]/'results/flash-conditional'
SYSTEM = (b.ROOT/'prompts/prompt.md').read_text()
MODEL = 'deepseek-flash'


def turn(calls, content):
    if not calls:
        return content or ''
    texts = []
    for tc in calls:
        fn = tc['function']
        try:
            args = json.loads(fn['arguments'])
        except ValueError:
            return '<tool_call>INVALID</tool_call>'
        texts.append('<tool_call>\n'+json.dumps(dict(name=fn['name'], arguments=args))+'\n</tool_call>')
    return '\n'.join(texts)


def audit():
    OUT.mkdir(exist_ok=True, parents=True)
    jobs = []
    checks = []
    for split, rows, path, digest in [
        ('test', b.split_rows('test'), b.OUT/'test.jsonl', b.FROZEN_TEST_SHA256),
        ('holdout', c.generate(100, True), c.OUT/'holdout.jsonl',
         json.loads((c.OUT/'freeze.json').read_text())['holdout_sha256'])]:
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == digest
        frozen = list(map(json.loads, raw.splitlines()))
        assert [b.export_row('test', x) for x in rows] == frozen
        for i, (row, full) in enumerate(zip(frozen, rows)):
            gen = _case_steps(row, i, SYSTEM)
            next(gen)
            turns = [m for m in full['messages'] if m['role']=='assistant']
            for j, m in enumerate(turns):
                try:
                    gen.send((turn(m.get('tool_calls'),m['content']),0,0,0))
                except StopIteration as end:
                    assert j == len(turns)-1
                    res = end.value
                    break
            else:
                raise ValueError(row['case_id'])
            checks.append(dict(split=split, case_id=row['case_id'], kind=row['query_type'],
                               plan=res['plan_ok'], strict=res['e2e_strict_ok']))
            if row['query_type']=='conditional':
                jobs.append((split,i,row))
    assert len(jobs)==300 and len(checks)==700
    (OUT/'gold.json').write_text(json.dumps(checks,indent=1))
    print('Gold',len(checks),sum(r['plan'] for r in checks),sum(r['strict'] for r in checks),flush=True)
    assert all(r['strict'] and r['plan'] for r in checks)
    return jobs


def request(messages, tools, key):
    payload = dict(model=MODEL, messages=messages, tools=tools, temperature=0,
                   max_tokens=256, thinking={'type':'disabled'}, stream=False)
    req = urllib.request.Request('https://api.deepseek.com/chat/completions',
                                 data=json.dumps(payload).encode(),
                                 headers={'Content-Type':'application/json','Authorization':'Bearer '+key})
    for n in range(4):
        try:
            with urllib.request.urlopen(req,timeout=75) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as e:
            if e.code not in (429,500,502,503,504) or n==3:
                raise RuntimeError(f'HTTP {e.code}') from None
        except (OSError,ValueError):
            if n==3:
                raise
        time.sleep(2**n)


def run(job,key):
    split,i,row=job
    gen=_case_steps(row,i,SYSTEM)
    messages=next(gen)
    trace=[]
    while True:
        t=time.monotonic()
        result=request(messages,row['tools'],key)
        ms=(time.monotonic()-t)*1000
        choice=result['choices'][0]
        msg=choice['message']
        usage=result['usage']
        assert not msg.get('reasoning_content') and not usage.get('completion_tokens_details',{}).get('reasoning_tokens')
        trace.append(dict(model=result['model'],usage=usage,finish=choice['finish_reason'],ms=ms))
        try:
            messages=gen.send((turn(msg.get('tool_calls'),msg.get('content')),
                               usage['prompt_tokens'],usage['completion_tokens'],ms))
        except StopIteration as end:
            return dict(end.value,split=split,api=trace)


if __name__=='__main__':
    jobs=audit()
    if '--run' in sys.argv:
        key=next(x.split('=',1)[1].strip().strip('"').strip("'") for x in (b.ROOT/'.env').read_text().splitlines() if x.startswith('DEEPSEEK_API_KEY='))
        meta=dict(model=MODEL,thinking='disabled',temperature=0,max_tokens=256,
                  prompt_sha256=hashlib.sha256(SYSTEM.encode()).hexdigest())
        manifest=OUT/'config.json'
        if manifest.exists():
            assert json.loads(manifest.read_text())==meta
        manifest.write_text(json.dumps(meta,indent=2))
        dest=OUT/'predictions.jsonl'
        done={json.loads(l)['case_id'] for l in dest.read_text().splitlines()} if dest.exists() else set()
        todo=[j for j in jobs if j[2]['case_id'] not in done]
        with dest.open('a') as f:
            if todo:
                first=run(todo.pop(0),key)
                print(json.dumps(first),file=f,flush=True)
                print(first['api'][0]['model'], first['case_id'],first['plan_ok'],flush=True)
            if '--one' not in sys.argv:
                with cf.ThreadPoolExecutor(5) as pool:
                    for r in pool.map(lambda job:run(job,key),todo):
                        print(json.dumps(r),file=f,flush=True)
