"""One fixed-budget SFT intervention and a separate confirmation split."""
import json
import random
from collections import Counter
import copy
import hashlib
if __package__:
    from .build_branch_dataset import (b, EDGES, H, M, G, J, P, L, RULES, pair, dump,
                                       keys, OUT, summary_matches, evidence_matches)
else:
    from build_branch_dataset import (b, EDGES, H, M, G, J, P, L, RULES, pair, dump,
                                      keys, OUT, summary_matches, evidence_matches)
from plan import event_batches

DEST = b.ROOT.parents[1] / 'results/e4'
# Balanced LoRA keeps the training set size fixed and reserves CONFIRM for evaluation.
TRAIN = [
    'Check {a}. If {c}, also check {b}. Otherwise stop.',
    'I only need {b} if {c}. Always start with {a}.',
    'Determine whether {c} by examining {a}. If so, retrieve {b} next.',
    'Do not request {b} unless {c}. Look at {a} first.',
    'Read {a} first and only follow up with {b} when {c}.',
    'Delay the check of {b} until {a} shows that {c}. Check {a} now.',
    'Can you check {a} and, if {c}, get {b} too?',
    'For {b}, first verify that {c} using {a}. Include it only then.',
    'Initial check: {a}. If {c}, next check: {b}. Otherwise finish.',
    'Get {b} only if {c}, as determined by checking {a} first.',
]
CONFIRM = [
    'The work order starts with {a}. It expands to cover {b} only in the case of {c}.',
    'Whether to include {b} depends on {a}. Collect the latter now and add the former only for {c}.',
    'Please record {a}. I want one additional item, {b}, exclusively in the presence of {c}.',
    'A request for {b} is pending. Resolve it by inspecting {a} and grant it only on finding {c}.',
    'Take a reading of {a} for me. Evidence of {c} means you should also obtain {b}.',
    'Treat {b} as optional until you run {a}. It is needed if and only if you observe {c}.',
    'I need {a} regardless of the outcome. In case of {c}, extend the report with {b}.',
    'No need for {b} except in the event of {c}. Please investigate that possibility with {a} first.',
    'Run {a} as a preliminary check. On detecting {c}, carry on to {b}. Otherwise that is all.',
    'Could you add {b} exclusively for {c}? Begin the investigation with {a}.',
    'Start the audit with {a}. Limit further work to {b}, and only for {c}.',
    'Decide on {b} after reading {a}. Include it for {c} and omit it in all other cases.',
    'The first item on my list is {a}. A result indicating {c} adds {b} to the list.',
    'Collect {b} as a second step only in response to {c}. Your first step is {a}.',
    'Retrieve {a} for this ticket. If you see {c}, the ticket requires {b} as well.',
    'Withhold {b} unless you encounter {c} in the initial inspection of {a}. Run that inspection now.',
    'Begin the report with {a}. Expand it with {b} solely if the finding is {c}.',
    'I am interested in {b} in the specific case of {c}. Always examine {a} before making that call.',
    'Please look into {a}. Finding {c} is the sole reason to move on to {b}.',
    'The follow-up item is {b}. Execute it only for {c}, which you must check for first via {a}.',
]
WORDS = {H:'the HTTP endpoint status', M:'resident memory over {} readings',
         G:'GPU activity and board power', J:'board temperatures and load averages',
         P:'the {} most CPU-intensive processes', L:'the final {} service log lines'}
EVENT = {(H,L):'service downtime', (M,P):'a sustained rise in resident memory',
         (J,G):'excessive temperature', (J,P):'high system load',
         (G,J):'heavy GPU use', (P,M):'a CPU-intensive process above the limit'}


# Spread six dependencies over ten phrasings and keep separate pools for stop and follow-up cases.
def training_pairs():
    rng = random.Random(44261)
    # Across the first 180 pairs each edge sees every template three times.
    slots = [(edge, i % 10) for edge in EDGES for i in range(33)]
    slots += [(EDGES[0], 4), (EDGES[1], 5)]
    rng.shuffle(slots)
    pools = {1: [], 2: []}
    for i, (edge, fmt) in enumerate(slots):
        a, z = edge
        _, pos = pair(i, edge, '{a} {b}', rng, False)
        batch = [t[0] for t in event_batches(pos['messages'])]
        args = {M: {}, P: {"by":"cpu"}, L: {}}
        # Alternating parameter values within each edge/template family.
        k = sum(1 for s in slots[:i] if s == (edge, fmt))
        for name, field, lo, width in [(M,'samples',3,8),(P,'limit',2,7),(L,'lines',10,36)]:
            args[name][field] = lo + (fmt + k * (width//2 + (width%2 == 0))) % width
        batch = [(n, args.get(n, {})) for n, _ in batch]
        labels = [b.LANG['train'][2][b.N12_TELEMETRY_TOOLS.index(n)].format(*list(arg.values())[-1:]) for n,arg in batch]
        q = TRAIN[fmt].format(a=labels[0], b=labels[1], c=RULES[edge])
        for yes in (False, True):
            snap = copy.deepcopy(pos['telemetry_snapshot'])
            v = snap[a]
            boundary = i % 3 != 0
            level = (80 + (i%2)/10 if yes else 79.9) if boundary else (
                round(rng.uniform(82,99),1) if yes else round(rng.uniform(10,74),1))
            if a == H and not yes:
                snap[a] = b.make_randomized_snapshot('healthy',rng)[H]
            elif a == M:
                n = args[M]['samples']
                start = 1000 * rng.randint(30, 190)
                # Parts per thousand place examples just below, at and above 15% RSS growth.
                ratio = (150+i%2 if yes else 149) if boundary else (320 if yes else 40)
                vals = [start + round(start*ratio*min(j,n-1)/(1000*(n-1))) for j in range(10)]
                v.update(rss_kib=vals, delta_kib=vals[-1]-start)
            elif a == G:
                v['gpu_load_percent'] = level
            elif a == P:
                v['processes'][0]['cpu_percent'] = level
            elif a == J and z == G:
                v['temperatures_c']['cpu-thermal'] = level
            elif a == J:
                v['load_1m'] = (4+(i%2)/100 if yes else 3.99) if boundary else (5.2 if yes else 1.9)
            if not yes and i%10 == 3:
                snap[a] = {'ok':False,'error':'Probe unavailable'}
            # Derive the decision from the visible sample window, including values right next to the threshold.
            first = b.ReplayExecutor(snap,scenario='healthy').execute(*batch[0])
            target = 'high_load' if edge == (J,P) else b.FAULT[a]
            assert (b.derive_ground_truth([first],True)[0] == target) == yes, (i,first)
            hint = f'dag_drilldown:{a}->{z}' if yes else f'dag_early_stop:{a}'
            group = f'e4train-{i}'
            pools[1+yes].append(b.make_row(f'{group}-{int(yes)}',group,q,snap,[[t] for t in batch[:1+yes]],hint))
    for pool in pools.values():
        rng.shuffle(pool)
    return pools


# Reserve fresh phrasings for 100 pairs. Each pair shares a question but requires two different plans.
def confirmation():
    rng = random.Random(72625)
    rows = []
    for i in range(100):
        edge = EDGES[i%6]
        two = list(pair(i,edge,'{a} {b}',rng,True))
        labels = [WORDS[n].format(*list(args.values())[-1:])
                  for batch in event_batches(two[1]['messages']) for n,args in batch]
        fmt = CONFIRM[(i//6 + 3*(i%6))%20]
        for r in two:
            r['group_id'] = f'e4check-{i}'
            r['case_id'] = r['case_id'].replace('novel-', 'e4check-')
            r['messages'][1]['content'] = fmt.format(a=labels[0], b=labels[1], c=EVENT[edge])
            rows.append(r)
    rng.shuffle(rows)
    return rows


# Replace rows at the original call depth so the training budget stays fixed.
def main():
    folder = b.ROOT/'data/e4'
    folder.mkdir(exist_ok=True)
    pools = training_pairs()
    train = b.split_rows('train')
    for i,r in enumerate(train):
        if r['query_type'] == 'conditional':
            train[i] = pools[len(r['expected_calls'])].pop()
        elif r['source'] == 'teacher' and r['query_type'] != 'no_tool':
            # Rebuild concise summaries from the recorded readings and verify the diagnosis.
            rebuilt = b.make_row(r['case_id'],r['group_id'],r['messages'][1]['content'],
                                 r['telemetry_snapshot'],event_batches(r['messages']),scenario=r['scenario'])
            assert rebuilt['gold_diagnosis'] == r['gold_diagnosis']
            train[i] = rebuilt
    check = confirmation()
    assert not any(pools.values()) and len(train)==1600
    assert len({r['messages'][1]['content'] for r in check})==100
    assert len({r['case_id'] for r in check}) == 200
    for r in train+check:
        obs = [json.loads(t['content']) for t in r['messages'] if t['role']=='tool']
        diag = json.loads(r['messages'][-1]['content'])
        assert summary_matches(r,diag['summary'],obs) and evidence_matches(diag,obs), r['case_id']
    # Check the new examples against prior test and holdout data before writing any split.
    assert not keys(train)&keys(check)
    for path in [OUT/'holdout.jsonl', DEST.parent/'closure/blind.jsonl', b.OUT/'val.jsonl', b.OUT/'test.jsonl']:
        assert not keys(list(map(json.loads,path.read_text().splitlines()))) & (keys(train)|keys(check)), path
    hashes = {'train':dump(folder/'train.jsonl',[b.export_row('train',r) for r in train]),
              'roles':dump(folder/'roles.jsonl',[dict(kind=r['query_type'],group=r['group_id']) for r in train])}
    val = (OUT/'paired/val.jsonl').read_bytes()
    (folder/'val.jsonl').write_bytes(val)
    hashes['val'] = hashlib.sha256(val).hexdigest()
    dump(folder/'manifest.json',[dict(sha256=hashes)])
    sha = dump(DEST/'blind.jsonl',[b.export_row('test',r) for r in check])
    dump(DEST/'freeze.json',[dict(sha=sha,models=[f'17-e{e}-q{q}' for e in (3,4) for q in (4,8)],rounds=0,repeat=[],training=hashes)])
    print(hashes, sha, Counter(r['query_type'] for r in train))


if __name__ == '__main__':
    main()
