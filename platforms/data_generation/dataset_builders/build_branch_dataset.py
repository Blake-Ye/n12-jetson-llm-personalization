"""Rebuild paired training data and a sealed, independently worded evaluation split."""
import copy
import hashlib
import itertools
import json
import random
from collections import Counter
if __package__:
    from . import build_main_dataset as b
else:
    import build_main_dataset as b
from plan import summary_matches, evidence_matches

OUT = b.ROOT/"data/conditional-v1"
# Branch LoRA uses TRAIN wording. HOLD tests new phrasing of the same tool dependencies.
TRAIN = [
    "Begin with {a}. A finding that {c} warrants a second query for {b}. Otherwise finish there.",
    "Defer {b} until you have examined {a}. It is required only in the event that {c}.",
    "The primary reading is {a}. When it indicates that {c}, follow it up by retrieving {b}.",
    "Leave {b} out unless {c}. Make that decision from a fresh reading of {a}.",
    "Find out whether {c} using {a}. A positive result requires fetching {b} as well.",
    "For {b} the prerequisite is that {c}. Evaluate {a} to decide whether to fetch it.",
    "Retrieve {a}. Stop there unless {c}, in which case obtain {b}.",
    "Would you include {b} in the report only in cases where {c}? Use {a} to determine that.",
]
HOLD = [
    "My diagnostic checklist has a mandatory item ({a}) and an optional one ({b}). The latter becomes mandatory exactly when {c}.",
    "The extra reading I might need is {b}. Decide by querying {a}: proceed with the extra reading if {c}, otherwise omit it.",
    "Use {a} as the gate for this investigation. A result where {c} calls for {b}; all other results end the investigation.",
    "Is further inspection of {b} warranted? Establish whether {c} from {a} and perform the inspection if so, never otherwise.",
]
LEX = [
    ["service endpoint health","RSS over {} samples","GPU usage and power","board thermals and load","the top {} CPU processes","the last {} lines of service logs"],
    ["HTTP service availability","the resident memory trend from {} readings","GPU activity and power consumption","device temperature and load average","the {} processes with greatest CPU use","a service log extract of {} lines"]
]
H,M,G,J,P,L=b.N12_TELEMETRY_TOOLS
EDGES=list(b.N12_DAG_DRILLDOWN_EDGES)
RULES={(H,L):"the service is down",(M,P):"RSS is steadily increasing",(J,G):"the device is overheating",
       (J,P):"the system load is high",(G,J):"GPU usage is high",(P,M):"a process is consuming high CPU"}
def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def dump(path,rows):
    raw="".join(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n" for r in rows).encode()
    if path.exists() and path.read_bytes()!=raw:
        raise ValueError(f"Frozen file differs: {path}")
    path.write_bytes(raw)
    return sha(raw)

def calls(names,rng,hold):
    args={M:{"samples":rng.randint(3,10)},L:{"lines":rng.randint(10,45)},P:{"by":"cpu","limit":rng.randint(2,8)}}
    batch=[(n,args.get(n,{})) for n in names]
    labels=[LEX[hold][b.N12_TELEMETRY_TOOLS.index(n)].format(*list(a.values())[-1:]) for n,a in batch]
    return batch,labels

# Generate both outcomes from one request and one dependency edge. Only the first probe gates the second.
def pair(i,edge,fmt,rng,hold):
    a,z=edge
    batch,(x,y)=calls(edge,rng,hold)
    query=fmt.format(a=x,b=y,c=RULES[edge])
    base=b.make_randomized_snapshot("healthy",rng)
    group=("novel" if hold else "paired")+f"-{i}"
    fault="high_load" if edge==(J,P) else b.FAULT[a]
    if i%10==2:
        base[z]={"ok":False,"error":"Probe unavailable"}
    # Both cases ask the same question. The first reading determines whether to stop or continue.
    for positive in (False,True):
        snap=copy.deepcopy(base)
        v=snap[a]
        boundary=i%5 in (0,1)
        level=(80.0+(i%2)*0.1 if positive else 79.9) if boundary else (
            round(rng.uniform(81,97),1) if positive else round(rng.uniform(15,77),1))
        if a==H:
            if positive:
                v.update(state="unavailable",http_status=503)
        elif a==M:
            n=batch[0][1]["samples"]
            start=v["rss_kib"][0]
            ratio=(0.152 if positive else 0.148) if boundary else (0.32 if positive else 0.05)
            vals=[round(start*(1+ratio*min(k,n-1)/(n-1))) for k in range(10)]
            v.update(rss_kib=vals,delta_kib=vals[-1]-start)
        elif a==G:
            v["gpu_load_percent"]=level
        elif a==P:
            v["processes"][0]["cpu_percent"]=level
        elif z==G:
            v["temperatures_c"]["cpu-thermal"]=level
        else:
            v["load_1m"]=(4.0 if positive else 3.99) if boundary else (6.1 if positive else 1.8)
        if not positive and i%10==3:
            snap[a]={"ok":False,"error":"Probe unavailable"}
        # Recompute the branch from the actual tool result before accepting the intended label.
        obs=b.ReplayExecutor(snap,scenario="healthy").execute(*batch[0])
        follow=b.derive_ground_truth([obs],True)[0]==fault
        assert follow==positive,(edge,obs)
        hint=f"dag_drilldown:{a}->{z}" if follow else f"dag_early_stop:{a}"
        yield b.make_row(group+f"-{int(follow)}",group,query,snap,[[c] for c in batch[:1+follow]],hint)

# Use separate seeds and wording for training and held-out cases.
def generate(n,hold):
    rng=random.Random(13751 if hold else 8107)
    edges=(EDGES*(n//6+1))[:n]
    rng.shuffle(edges)
    formats=HOLD if hold else TRAIN
    rows=[r for i,edge in enumerate(edges) for r in pair(i,edge,formats[i%len(formats)],rng,hold)]
    if hold:
        # Independent requests check whether the model still batches parallel calls.
        for i in range(100):
            batch,labels=calls(rng.sample(list(b.N12_TELEMETRY_TOOLS),2+i%2),rng,True)
            query="Gather these independent readings together in one pass: "+" and ".join(labels)+"."
            snap=b.make_randomized_snapshot("healthy" if i%2 else b.FAULT[batch[0][0]],rng)
            rows.append(b.make_row(f"control-{i}",f"control-{i}",query,snap,[batch]))
    rng.shuffle(rows)
    return rows

# Check for leakage even if a duplicate question or snapshot has been assigned a new ID.
def keys(rows):
    return {(key,str(r[key])) for r in rows for key in ("case_id","group_id")} | {
        ("text",r["messages"][1]["content"].casefold()) for r in rows} | {
        ("snap",json.dumps(r["telemetry_snapshot"],sort_keys=True)) for r in rows}

# Verify the original split first. Change conditional examples while holding validation data fixed.
def main():
    OUT.mkdir(exist_ok=True,parents=True)
    old={s:b.split_rows(s) for s in ("train","val","test")}
    for s,records in old.items():
        assert [b.export_row(s,r) for r in records]==list(map(json.loads,(b.OUT/f"{s}.jsonl").read_text().splitlines()))
    revised=generate(200,False)
    hold=generate(100,True)
    prior=set.union(*(keys(x) for x in old.values()))
    assert not (keys(hold)&(prior|keys(revised))) and not (keys(revised)&prior)
    for r in revised+hold:
        obs=[json.loads(m["content"]) for m in r["messages"] if m["role"]=="tool"]
        diag=json.loads(r["messages"][-1]["content"])
        assert summary_matches(r,diag["summary"],obs) and evidence_matches(diag,obs),r["case_id"]
    # Preserve the order and depth of every assistant-turn sequence.
    pools={k:[r for r in revised if len(r["expected_calls"])==k] for k in (1,2)}
    new=[pools[len(r["expected_calls"])].pop() if r["query_type"]=="conditional" else r for r in old["train"]]
    assert not any(pools.values())
    manifest={"holdout_sha256":dump(OUT/"holdout.jsonl",[b.export_row("test",r) for r in hold]),
              "holdout_counts":dict(Counter(r["query_type"] for r in hold))}
    for key,rs in (("original",old["train"]),("paired",new)):
        folder=OUT/key
        folder.mkdir(exist_ok=True)
        if key=="paired":
            dump(folder/"train.jsonl",[b.export_row("train",r) for r in rs])
        else:
            (folder/"train.jsonl").write_bytes((b.OUT/"train.jsonl").read_bytes())
        (folder/"val.jsonl").write_bytes((b.OUT/"val.jsonl").read_bytes())
        hashes={s:sha((folder/f"{s}.jsonl").read_bytes()) for s in ("train","val")}
        hashes["roles"]=dump(folder/"roles.jsonl",[dict(kind=r["query_type"],group=r["group_id"]) for r in rs])
        dump(folder/"manifest.json",[dict(sha256=hashes)])
        manifest[key]=hashes
    dump(OUT/"freeze.json",[manifest])
    print(manifest)

if __name__=="__main__":
    main()
