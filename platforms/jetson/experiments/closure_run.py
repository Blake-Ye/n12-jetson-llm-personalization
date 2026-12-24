"""Orin independent paired evaluation and three repeated blocks on an isolated port."""
import hashlib, json, sys, time, urllib.request
from pathlib import Path
from types import SimpleNamespace
from replay import renderer, run_case, measured, power_reader
from guard import snapshot

def main():
    argv=sys.argv[1:]
    repeat_only=argv[0]=='--repeat-only' if argv else False
    blind_only=bool(argv and argv[0]=='--blind-only')
    if repeat_only or blind_only:
        argv=argv[1:]
    dest=Path(argv[0])
    name=argv[1]
    freeze=json.loads((dest/'freeze.json').read_text())
    if not repeat_only:
        assert name in freeze['models']
    args=SimpleNamespace(cache=True,port=18081)
    with urllib.request.urlopen("http://127.0.0.1:18081/props") as f:
        model=Path(json.load(f)['model_path'])
    assert model.resolve()==Path(argv[2]).resolve()
    with model.open('rb') as stream:
        sha=hashlib.file_digest(stream,'sha256').hexdigest()
    # Verify the exact dataset bytes before selecting a warm-up or repeat case by index.
    def split(key):
        root=Path("data/v6")
        raw=(root/f'{key}.jsonl').read_bytes()
        assert hashlib.sha256(raw).hexdigest()==json.loads((root/'manifest.json').read_text())['sha256'][key]
        return list(map(json.loads,raw.splitlines()))
    test=split('test')
    warm=split('val')[4]
    prompt=Path('prompts/base.md').read_text()
    template=renderer()
    power=power_reader()
    def play(row,i):
        return run_case(row,i,prompt,template,args)
    blocks=[]
    # Confirmation uses new paired questions. Repeats reuse fixed test indices
    # to measure run-to-run variation on exactly the same workload.
    if not repeat_only:
        raw=(dest/'blind.jsonl').read_bytes()
        assert hashlib.sha256(raw).hexdigest()==freeze['sha']
        blocks.append(('blind',list(enumerate(map(json.loads,raw.splitlines())))))
    blocks.extend((f'repeat-{k}',[(i,test[i]) for i in freeze['repeat']]) for k in range(0 if blind_only else freeze['rounds']))
    for block,items in blocks:
        # Warm the cache on a validation question outside the measured time and energy window.
        play(warm,4)
        with (dest/f'{name}-{block}.jsonl').open('x') as f:
            for j,(idx,case) in enumerate(items):
                if j%25==0:
                    time.sleep(5)
                    while snapshot()['tj']>=62:
                        time.sleep(5)
                rec=measured(power,lambda: play(case,idx))
                rec.update(model_sha256=sha,system_sha256=hashlib.sha256(prompt.encode()).hexdigest())
                print(json.dumps(rec),file=f,flush=True)
        print(name,block,len(items),flush=True)
if __name__=='__main__':main()
