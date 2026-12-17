"""Rescore persisted assistant answers. Never use target fields to generate actions."""
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'train_scripts'))
from eval_sft import _parse_diagnosis_json
from plan import summary_matches

ROOT = HERE.parents[1] / 'results'
ACTIONS = dict(healthy='none', high_load='inspect_hardware', thermal_warning='inspect_hardware',
               memory_growth='inspect_memory', service_unresponsive='inspect_service',
               unresolved='collect_more_data', info='none')
# Accept only explicit, directionally supported comparisons; keep measurements intact.
THRESHOLD = re.compile(
    r'\b(?P<direction>exceeds?|exceeded|above|over|below|under)\s+(?:the\s+)?'
    r'(?:(?:thermal|high[- ]cpu|gpu|cpu)\s+(?:limit|threshold)\s+of\s+)?'
    r'(?P<number>80(?:\.0+)?)\s*°?(?P<unit>c\b|%)'
    r'(?:\s+(?:high[- ]cpu|cpu|gpu|thermal|high[- ]load))?(?:\s+(?:threshold|limit))?', re.I)


def mapped(diag):
    return {**diag, 'action_code': ACTIONS[diag['status']]}


def summary_v2(case, text, obs):
    if not isinstance(text, str) or not 0 < len(text.split()) <= 25:
        return False

    valid = True

    def replace(m):
        nonlocal valid
        context = text[max(0, m.start()-60):m.end()].lower()
        thermal = m['unit'].lower() == 'c'
        if thermal:
            if not re.search(r'thermal|temp|°c|\d\s*c\b|heat',context):
                return m[0]
            key = 'get_jetson_status'
        else:
            domains = re.findall(r'\b(cpu|gpu|rss|disk|memory)\b', context)
            if not domains or domains[-1] not in ('cpu','gpu'):
                return m[0]
            key = 'get_top_processes' if domains[-1] == 'cpu' else 'get_gpu_and_power'
        vals = []
        for o in obs:
            if not o.get('ok') or o['tool'] != key:
                continue
            d = o['data']
            if thermal:
                zones = d.get('temperatures_c',{})
                targets = re.findall(r'\b(cpu|gpu)\b',context)
                if targets:
                    if any(t+'-thermal' not in zones for t in targets):
                        return m[0]
                    vals.extend(zones[t+'-thermal'] for t in targets)
                else:
                    vals.extend(zones.values())
            elif key == 'get_top_processes':
                vals.extend(p.get('cpu_percent') for p in d.get('processes',[]))
            else:
                vals.append(d.get('gpu_load_percent'))
        vals = [v for v in vals if isinstance(v,(int,float))]
        below = m['direction'].lower() in ('below','under')
        peak = min(vals) if vals and thermal and not below and (targets or 'zones' in context) else max(vals, default=0)
        if not vals:
            return m[0]
        if not (max(vals)<80 if below else peak>80):
            valid = False
            return m[0]
        # Replace just the number in the verification copy, preserving tool keywords.
        i,j = m.span('number')
        return m[0][:i-m.start()] + 'threshold' + m[0][j-m.start():]

    checked = THRESHOLD.sub(replace,text)
    return valid and summary_matches(case, checked, obs)


def variants(r,case):
    original = r['e2e_strict_ok']
    diag,strict,_ = _parse_diagnosis_json(r['final_raw_output'])
    if not (strict and r['strict_json_ok'] and r['plan_ok'] and r['status_ok']
            and r['evidence_ok'] and not r.get('budget_exhausted')):
        return (original,)*4
    action = mapped(diag)['action_code'] == r['gold_action_code']
    summary = r['summary_ok']
    improved = (summary_v2(case,diag['summary'],r['observations'])
                if THRESHOLD.search(diag['summary']) else summary)
    assert original == (summary and r['action_ok']), r['case_id']
    return original, improved and r['action_ok'], summary and action, improved and action


def main(out):
    truth = {r['case_id']:r for path in ('v6/test','v6/val','conditional-v1/holdout')
             for r in map(json.loads,(HERE/f'data/{path}.jsonl').read_text().splitlines())}
    legacy = {r['case_id']:r for path in ('test','val')
              if (HERE/f'data/sft_qwen3/{path}.jsonl').exists()
              for r in map(json.loads,(HERE/f'data/sft_qwen3/{path}.jsonl').read_text().splitlines())}
    names = ['original','summary_v2','action_only','combined']
    records, changes = [], []
    for path in sorted(ROOT.rglob('*.jsonl')):
        with path.open() as f:
            first = f.readline()
            if not first or 'e2e_strict_ok' not in json.loads(first):
                continue
            old = path.relative_to(ROOT).parts[0].startswith(('test-bp-', 'prompt-v2-', 'v3-'))
            if old and not legacy:
                continue
            f.seek(0)
            by_split = defaultdict(list)
            for r in map(json.loads,f):
                k = r['case_id']
                split = k.split('-')[0]
                if split in ('novel','control'):
                    split = 'holdout'
                case = (legacy if old else truth).get(k)
                if case is None:
                    raise ValueError((path,k))
                values = variants(r,case)
                by_split[split].append((r,values))
                if len(set(values))>1:
                    changes.append([path.relative_to(ROOT),k,*map(int,values)])
            for split,rows in by_split.items():
                for kind in ('all','conditional','parallel'):
                    sub = [(r,v) for r,v in rows if kind=='all' or r['query_type']==kind]
                    if not sub:
                        continue
                    groups = defaultdict(list)
                    for r,v in sub:
                        groups[r['group_id']].append(v)
                    pairs = split=='holdout' and kind=='conditional'
                    if pairs:
                        assert all(len(g)==2 for g in groups.values())
                    records.append([path.relative_to(ROOT),split,kind,len(sub),sum(r['plan_ok'] for r,v in sub),
                                    *[sum(v[i] for r,v in sub) for i in range(4)],
                                    *[sum(all(v[i] for v in g) for g in groups.values()) if pairs else '' for i in range(4)]])
    for filename,header,rows in [
        ('rescored.csv',['source','split','kind','n','plan',*names,*['pairs_'+n for n in names]],records),
        ('changes.csv',['source','case_id',*names],changes)]:
        with (out/filename).open('w',newline='') as f:
            csv.writer(f).writerows([header,*rows])
    print(len({r[0] for r in records}), sum(r[3] for r in records if r[2]=='all'), len(changes))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
