"""Recompute 1.7B failure attribution and the predeclared 0.6B transfer gate."""
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import sys

FT = Path(__file__).resolve().parents[2] / "platforms/workstation"
sys.path.insert(0, str(FT / 'train_scripts'))
from plan import expected_batches, signatures

RESULTS = FT.parents[1] / 'results'
ROOT = RESULTS / 'conditional-F95MKzQx'


def read(path):
    rows = list(map(json.loads, path.read_text().splitlines()))
    index = {r['case_id']: r for r in rows}
    assert len(rows) == len(index)
    return index


def error(row, case):
    # Find the first failed decision, from the prerequisite call through the final diagnosis.
    gold = expected_batches(case)
    batches = row['turn_batches']
    if row['plan_ok']:
        return 'ok' if row['e2e_strict_ok'] else 'final'
    if not batches:
        return 'none'
    if len(batches[0]) > 1:
        return 'rush'
    if signatures(batches[:1]) != signatures(gold[:1]):
        return 'first'
    if len(gold) == 1:
        return 'extra'
    return 'stop' if len(batches) == 1 else 'second'


def stats(pred, truth):
    assert pred.keys() == truth.keys()
    result = {'total': len(pred), 'strict': sum(r['e2e_strict_ok'] for r in pred.values())}
    for kind in ('conditional', 'parallel'):
        sub = [r for r in pred.values() if r['query_type'] == kind]
        result[kind] = dict(n=len(sub), plan=sum(r['plan_ok'] for r in sub),
                            strict=sum(r['e2e_strict_ok'] for r in sub))
        if kind == 'conditional':
            result['errors'] = Counter(error(r, truth[r['case_id']]) for r in sub)
            groups = defaultdict(list)
            for r in sub:
                groups[r['group_id']].append(r)
            if len(groups) == 100 and all(len(g) == 2 for g in groups.values()):
                result['pairs'] = {key: sum(all(r[key] for r in g) for g in groups.values())
                                   for key in ('plan_ok', 'e2e_strict_ok')}
    return result


def prompts(rows):
    return {k: v['server_turns'][0]['prompt_sha256'] for k, v in rows.items()}


def diagnose():
    gold = read(FT.parent / 'data_generation/data/v6/test.jsonl')
    paths = dict(hf=RESULTS / 'n12-weighted-17b8nkWam7F/logs/eval_predictions_lora.jsonl',
                 bf16=ROOT / 'probe17/test-bf16.jsonl', q4=ROOT / 'probe17/test-q4.jsonl',
                 orin=RESULTS / 'orin-weighted-v6/1.7B-lora/predictions.jsonl')
    pred = {k: read(p) for k, p in paths.items()}
    assert prompts(pred['bf16']) == prompts(pred['q4']) == prompts(pred['orin'])
    result = {k: stats(rows, gold) for k, rows in pred.items()}
    margins = [read(ROOT / f'margin-{p}.jsonl') for p in ('bf16', 'q4')]
    a, b = margins
    assert a.keys() == b.keys() == {k for k, r in gold.items() if r['query_type'] == 'conditional'}
    assert all(a[k]['sha'] == b[k]['sha'] and a[k]['follow'] == b[k]['follow'] for k in a)
    yes = [k for k in a if a[k]['follow']]
    # A positive margin favors another tool call over starting the final JSON answer.
    result['forced'] = dict(
        follow_n=len(yes),
        flips=Counter(a[k]['output'] + ' -> ' + b[k]['output'] for k in yes),
        median_margin=[median(m[k]['top']['<tool_call>'] - m[k]['top']['{"'] for k in yes)
                       for m in margins],
        false_continue=[sum(r['output'] == '<tool_call>' for r in m.values() if not r['follow'])
                        for m in margins])
    return result


def evaluate():
    out = {}
    passed = True
    for dataset, path in [('val', 'v6/val'), ('holdout', 'conditional-v1/holdout')]:
        gold = read(FT.parent / f'data_generation/data/{path}.jsonl')
        ref = None
        for precision in ('q4', 'bf16'):
            group = out[dataset + '-' + precision] = {}
            for v in ('E0', 'E1', 'E2', 'E3'):
                stem = ('' if dataset == 'val' else 'holdout-') + v + '-' + precision
                pred = read(ROOT / f'eval/{stem}.jsonl')
                if ref is None:
                    ref = prompts(pred)
                assert ref == prompts(pred)
                group[v] = stats(pred, gold)
            base, new = group['E0'], group['E3']
            for metric in ('plan', 'strict'):
                passed &= new['conditional'][metric] > base['conditional'][metric]
                passed &= new['parallel'][metric] >= base['parallel'][metric]
            if dataset == 'val':
                passed &= new['strict'] >= base['strict']
    out['transfer'] = passed
    return out


if __name__ == '__main__':
    data = {'probe17': diagnose()}
    if '--probe-only' not in sys.argv:
        data['ablation'] = evaluate()
    print(json.dumps(data, indent=2))
