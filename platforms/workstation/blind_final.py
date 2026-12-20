"""Frozen synthetic paired check on familiar edges, independent wording and snapshots."""
import random
import json
from collections import Counter
from conditional_data import b, EDGES, H,M,G,J,P,L, pair, dump, keys, OUT

DEST=b.ROOT.parents[1]/"results/closure"
STEMS=[
"Start by collecting {a}. Add {b} solely on confirmation of {c}.",
"Check {a} first. I also want {b}, but skip that part absent evidence of {c}.",
"Use {a} to make a decision about {c}. A positive decision should trigger {b}; a negative one ends the check.",
"Please get {a}. No extra reads unless you find {c}, in which case include {b}.",
"Investigate {c} via {a}. Report {b} as a follow-up only on a hit.",
"Fetch {a} now. Reserve {b} for a result showing {c}.",
"First look at {a}. Treat {c} as the only reason to request {b} afterwards.",
"Read {a}, then end the session unless there is {c}. If there is, also get {b}.",
"Use {a} for triage. Escalate to {b} if and only if that shows {c}.",
"Only your initial check of {a} is compulsory. If it reveals {c}, obtain {b} too.",
"I may need {b}. Please decide by checking {a} first and get the extra details only upon {c}.",
"Do not collect {b} by default. First examine {a}; include the extra reading only for {c}.",
"Before fetching {b}, read {a}. Go ahead with that follow-up exactly when you detect {c}.",
"Put {b} on hold until {a} is available. Release that request only for {c}.",
"Leave {b} out of the initial round. Read {a} and add the deferred check only if you find {c}.",
"Should we retrieve {b}? First consult {a}. Proceed only on evidence of {c}.",
"Keep {b} conditional on {c}. Run {a} first to settle that question.",
"Skip {b} unless your first check, {a}, points to {c}. If it does, include both.",
"To justify a follow-up for {b}, I need confirmation of {c}. Start with {a}, then follow up only if confirmed.",
"Reserve {b} for {c}. Establish that condition using {a} before deciding whether to proceed."
]
WORDS={H:'the local HTTP health check',M:'a {}-sample process RSS series',G:'the GPU utilization and wattage reading',J:'the board temperature and load report',P:'the {} highest CPU consumers',L:'the latest {} service log lines'}
CONDITIONS={(H,L):'a failed health check',(M,P):'sustained RSS growth',(J,G):'overheating',(J,P):'elevated system load',(G,J):'excessive GPU utilization',(P,M):'high CPU usage by a process'}

def main():
    rng=random.Random(265172)
    rows=[]
    order=list(range(100))
    rng.shuffle(order)
    for i,slot in enumerate(order):
        edge=EDGES[slot%6]
        two=list(pair(i,edge,'{a} {b}',rng,True))
        a,z=edge
        def label(j):
            args=two[1]['expected_calls'][j][0]['args']
            return WORDS[edge[j]].format(*list(args.values())[-1:])
        fmt=STEMS[(slot//6)%2*10+(slot//12+3*(slot%6))%10]
        q=fmt.format(a=label(0),b=label(1),c=CONDITIONS[edge])
        for r in two:
            r['case_id']=r['case_id'].replace('novel-','blind-')
            r['group_id']=r['group_id'].replace('novel-','blind-')
            r['messages'][1]['content']=q
            rows.append(r)
    assert len({r['messages'][1]['content'] for r in rows})==100
    assert len(set(r['case_id'] for r in rows))==200
    for p in [OUT/'holdout.jsonl',OUT/'paired/train.jsonl',*(b.OUT/f'{s}.jsonl' for s in ('train','val','test'))]:
        old=list(map(json.loads,p.read_text().splitlines()))
        assert not {r['messages'][1]['content'].casefold() for r in rows}&{r['messages'][1]['content'].casefold() for r in old}
        if 'telemetry_snapshot' in old[0]:
            assert not keys(rows)&keys(old)
    rng.shuffle(rows)
    sha=dump(DEST/'blind.jsonl',[b.export_row('test',r) for r in rows])
    test=list(map(json.loads,(b.OUT/'test.jsonl').read_text().splitlines()))
    ids=[i for kind in sorted({r['query_type'] for r in test}) for i in rng.sample([i for i,r in enumerate(test) if r['query_type']==kind],10)]
    rng.shuffle(ids)
    dump(DEST/'freeze.json',[dict(sha=sha,repeat=ids,models=['17-e0-q4','17-e3-q4','17-e3-q8'],rounds=3)])
    print(sha)
if __name__=='__main__':main()
