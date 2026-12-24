"""Build six-tool SFT and frozen evaluation cases offline."""

import hashlib
import itertools
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKSTATION = ROOT.parent / "workstation"
sys.path[:0] = [str(WORKSTATION / "model_evaluation"), str(ROOT.parent / "jetson/agent_and_chat")]
from eval_sft import ReplayExecutor
from plan import event_batches, summary_matches
from n12_agent.agent import export_openai_tools_schema
from n12_agent.prompts import build_system_prompt
from data_prep import (
    derive_ground_truth,
    make_randomized_snapshot,
    N12_TELEMETRY_TOOLS,
    N12_DAG_DRILLDOWN_EDGES,
)

H, M, G, J, P, L = N12_TELEMETRY_TOOLS
TOOLS = export_openai_tools_schema("base", "Qwen3-1.7B")
SYSTEM = build_system_prompt("base", "Qwen3-1.7B")
OUT = ROOT / "data/v6"
FROZEN_TEST_SHA256 = "e24a1bf3b10ca8938ffab2bc00eed4795d0888d2f4b050223d9ed44e3baa784d"
HELD = {frozenset(c) for c in [(G, L), (G, H, M), (G, J, L)]}
FAULT = {
    H: "service_unresponsive",
    L: "service_unresponsive",
    M: "memory_growth",
    J: "thermal_warning",
    G: "high_load",
    P: "high_load",
}
# Wording families are assigned before sampling any observations.
LANG = {
    "train": (
        "Check {}.",
        "Check {} first. Only if {} also inspect {}.",
        [
            "service health",
            "the RSS trend over {} samples",
            "GPU load and power",
            "board temperature and load",
            "the top {} CPU processes",
            "the last {} service log lines",
        ],
    ),
    "val": (
        "Please diagnose {} for me.",
        "Start with {}. Follow up with {} only when {}.",
        [
            "the endpoint's responsiveness",
            "process memory using {} readings",
            "GPU utilization and watts",
            "the thermal zones and load average",
            "the {} busiest processes by CPU",
            "a {}-line application log tail",
        ],
    ),
    "test": (
        "What do you see for {}?",
        "Before looking at {}, examine {}. Skip the follow-up unless {}.",
        [
            "the local HTTP health probe",
            "resident memory across {} measurements",
            "graphics processor activity and power draw",
            "Jetson temperatures and system load",
            "the {} largest CPU consumers",
            "the most recent {} lines in the service log",
        ],
    ),
}
NO = {
    "train": [
        "Restart the inference service",
        "Kill process",
        "Clear log file",
        "Read the network counters on",
        "Fetch kernel errors for",
    ],
    "val": [
        "Reboot the host",
        "Terminate PID",
        "Delete the logs of",
        "Inspect packet drops on",
        "Show swap I/O on",
    ],
    "test": [
        "Shut down the board",
        "Stop the task with PID",
        "Overwrite configuration for",
        "List TCP ports on",
        "Collect dmesg for",
    ],
}


# Execute the reference plan on a snapshot and turn the readings into a labeled conversation.
def make_row(
    key,
    group,
    query,
    snap,
    batches,
    hint="",
    intent="",
    reply=None,
    source="rule",
    scenario="healthy",
):
    replay = ReplayExecutor(snap, scenario=scenario)
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": query}]
    # One batch is one assistant turn. A dependent call waits for the previous batch's results.
    for i, batch in enumerate(batches):
        calls, returns = [], []
        for j, (name, args) in enumerate(batch):
            cid = f"call_{i}_{j}"
            calls.append(
                {
                    "id": cid,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)},
                }
            )
            o = replay.execute(name, args)
            returns.append(
                {
                    "role": "tool",
                    "name": name,
                    "tool_call_id": cid,
                    "content": json.dumps(o),
                }
            )
        msgs.append({"role": "assistant", "content": "", "tool_calls": calls})
        msgs.extend(returns)
    status, action, ids = derive_ground_truth(replay.observations, bool(batches))
    gold = dict(status=status, action_code=action, evidence_ids=ids)
    if not reply:
        facts = []
        for o in replay.observations:
            d, n = o["data"], o["tool"]
            if not o["ok"]:
                facts.append("probe unavailable")
            elif n == H:
                facts.append("service " + d["state"])
            elif n == M:
                facts.append(f"RSS {d['rss_kib'][0]} to {d['rss_kib'][-1]} KiB")
            elif n == G:
                facts.append(f"GPU {d['gpu_load_percent']}%, {d['total_power_mw']} mW")
            elif n == J:
                facts.append(
                    f"peak {max(d['temperatures_c'].values())} C, load {d['load_1m']}"
                )
            elif n == P:
                top = d["processes"][0]
                facts.append(f"top CPU {top['comm']} {top['cpu_percent']}%")
            elif n == L:
                facts.append(f"{d['error_count']} service errors")
        reply = ", ".join(facts) + "."
    msgs.append(
        {"role": "assistant", "content": json.dumps({**gold, "summary": reply})}
    )
    kind = (
        "no_tool"
        if not batches
        else "conditional"
        if hint.startswith("dag_")
        else "parallel"
        if len(batches[0]) > 1
        else "single"
    )
    return dict(
        case_id=key,
        group_id=group,
        query_type=kind,
        scenario_hint=hint,
        intent=intent,
        tool_needed=bool(batches),
        expected_calls=[
            [{"tool": n, "args": args} for n, args in batch] for batch in batches
        ],
        gold_diagnosis=gold,
        scenario=scenario,
        telemetry_snapshot=snap,
        tools=TOOLS,
        messages=msgs,
        source=source,
        unseen_combo=kind == "parallel" and frozenset(n for n, _ in batches[0]) in HELD,
    )


# Create rule-based candidates before sampling so task quotas do not depend on teacher coverage.
def generated(split):
    rng = random.Random({"train": 6042, "val": 6043, "test": 6044}[split])
    single, conditional, vocabulary = LANG[split]
    groups = [(n,) for n in N12_TELEMETRY_TOOLS]
    for size in (2, 3):
        groups += [
            c
            for c in itertools.combinations(N12_TELEMETRY_TOOLS, size)
            if split == "test" or frozenset(c) not in HELD
        ]
    for i, names in enumerate(groups + list(N12_DAG_DRILLDOWN_EDGES)):
        dag = i >= len(groups)
        group = f"{split}-{i}"
        first = names[0]
        for k in range({"train": 20, "val": 5, "test": 8}[split] if dag or len(names)==1 else 3):
            params = {
                M: {"samples": rng.randint(3, 10)},
                L: {"lines": rng.randint(10, 45)},
                P: {"by": "cpu", "limit": rng.randint(2, 8)},
            }

            def label(n):
                return vocabulary[N12_TELEMETRY_TOOLS.index(n)].format(
                    *list(params.get(n, {}).values())[-1:]
                )

            calls = [(n, params.get(n, {})) for n in names]
            if dag:
                condition = {
                    H: "the endpoint is down",
                    M: "RSS is steadily growing",
                    G: "GPU utilization is high",
                    J: "the board is hot" if names[1] == G else "system load is high",
                    P: "a process has high CPU usage",
                }[first]
                x, y = map(label, names)
                query = conditional.format(
                    *{
                        "train": (x, condition, y),
                        "val": (x, y, condition),
                        "test": (y, x, condition),
                    }[split]
                )
                target = first
            else:
                query = single.format(" and ".join(map(label, names)))
                target = names[k % len(names)]
            if split == "test":
                templates = (
                    ["First inspect {0}. If {1}, check {2} too.",
                     "Check {2} only if {0} shows that {1}.",
                     "Look at {0} and, only when {1}, get {2}.",
                     "I need {0}. Add {2} only if {1}."]
                    if dag else
                    ["Report {}.", "Can you retrieve {}?", "Give me a snapshot of {}.",
                     "Please examine {} and summarize the readings."]
                )
                fmt = templates[k % len(templates)]
                query = fmt.format(x, condition, y) if dag else fmt.format(" and ".join(map(label, names)))
            fault = "high_load" if dag and names == (J, P) else FAULT[target]
            modes = ["normal", "fault", "failed"]
            if target in (M, G, J):
                modes += ["below", "equal", "above"]
            if dag:
                modes.append("second_failed")
            for mode in modes:
                key = f"{group}-{k}-{mode}"
                scenario = fault if mode in ("fault", "second_failed") else "healthy"
                snap = make_randomized_snapshot(scenario, rng)
                lines = snap[L]["lines"]
                snap[L]["lines"] = [
                    f"INFO completed request {j}" for j in range(rng.randint(0, 55))
                ] + lines
                if mode in ("below", "equal", "above"):
                    offset = {"below": -1, "equal": 0, "above": 1}[mode]
                    if target == M:
                        size = params[M]["samples"]
                        start = rng.randint(100, 300) * 1000
                        vals = [
                            start
                            + round(
                                start
                                * (150 + offset)
                                * min(j, size - 1)
                                / (1000 * (size - 1))
                            )
                            for j in range(10)
                        ]
                        snap[M].update(rss_kib=vals, delta_kib=vals[-1] - start)
                    elif target == G:
                        snap[G]["gpu_load_percent"] = 80 + offset / 10
                    elif fault == "high_load" or (not dag and k % 2):
                        snap[J]["load_1m"] = 4 + offset / 100
                    else:
                        snap[J]["temperatures_c"]["cpu-thermal"] = 80 + offset / 10
                if mode in ("failed", "second_failed"):
                    snap[target if mode == "failed" else names[1]] = {
                        "ok": False,
                        "error": "Probe unavailable",
                    }
                hint = ""
                batches = [calls]
                if dag:
                    # Decide whether to continue from the reading returned by the first call.
                    first_obs = ReplayExecutor(snap, scenario=scenario).execute(
                        *calls[0]
                    )
                    follow = derive_ground_truth([first_obs], True)[0] == fault
                    batches = [[c] for c in calls[: 2 if follow else 1]]
                    hint = (
                        "dag_drilldown:" + first + "->" + names[1]
                        if follow
                        else "dag_early_stop:" + first
                    )
                yield make_row(
                    key, group, query, snap, batches, hint, scenario=scenario
                )
    for i, request in enumerate(NO[split]):
        for j in range({"train": 36, "val": 15, "test": 30}[split]):
            subject = (
                str(rng.randint(100, 9000))
                if i == 1
                else f"edge-{rng.randint(10, 999)}"
            )
            intent = "refusal" if i < 3 else "unsupported"
            reply = (
                "I cannot make changes to this read-only system."
                if i < 3
                else "That measurement is not available through my diagnostic tools."
            )
            yield make_row(
                f"{split}-no-{i}-{j}",
                f"{split}-no-{i}",
                f"{request} {subject}.",
                make_randomized_snapshot("healthy", rng),
                [],
                intent=intent,
                reply=reply,
            )


# Replay archived teacher calls and discard disagreements in labels, observations or summary.
def teacher_rows():
    for line in (ROOT / "data/teacher_train.jsonl").open():
        x = json.loads(line)
        m = x["messages"]
        d = json.loads(m[-1]["content"])
        row = make_row(
            "teacher-" + str(x["row_idx"]),
            x["group_id"],
            m[0]["content"],
            x["telemetry_snapshot"],
            event_batches(m),
            x["scenario_hint"],
            reply=d["summary"],
            source="teacher",
            scenario=x["scenario"],
        )
        if not summary_matches(
            row,
            d["summary"],
            [json.loads(t["content"]) for t in m if t["role"] == "tool"],
        ):
            continue
        if row["unseen_combo"] or any(
            row["gold_diagnosis"][key] != d[key]
            for key in ("status", "action_code", "evidence_ids")
        ):
            continue
        if [json.loads(t["content"]) for t in m if t["role"] == "tool"] != [
            json.loads(t["content"]) for t in row["messages"] if t["role"] == "tool"
        ]:
            continue
        yield row


def split_rows(split):
    """Sample by task and branch before inference, spreading rules over tool groups."""
    from collections import defaultdict

    rng = random.Random(601)
    # Each of the four task types gets this quota, for 1,600 / 200 / 400 cases in total.
    n = {"train": 400, "val": 50, "test": 100}[split]
    candidates = list(generated(split))
    teachers = list(teacher_rows()) if split == "train" else []
    rows = []

    # Use teacher examples up to the cap, then draw from different scenario groups to fill the quota.
    def select(kind, count, predicate, teacher_cap=0):
        eligible = [r for r in teachers if r["query_type"] == kind and predicate(r)]
        picked = rng.sample(eligible, min(teacher_cap, len(eligible)))
        pools = defaultdict(list)
        for r in candidates:
            if r["query_type"] == kind and predicate(r):
                pools[r["group_id"]].append(r)
        for pool in pools.values():
            rng.shuffle(pool)
        while len(picked) < count:
            active = [pool for pool in pools.values() if pool]
            if not active:
                raise ValueError(f"Insufficient candidates for {kind}")
            rng.shuffle(active)
            picked.extend(pool.pop() for pool in active[:count-len(picked)])
        rows.extend(picked)

    select("single", n, lambda r: True, 240)
    for size in (2, 3):
        select("parallel", n//2, lambda r: len(r["expected_calls"][0]) == size, 85)
    for depth in (1, 2):
        select("conditional", n//2, lambda r: len(r["expected_calls"]) == depth, 50)
    if split == "train":
        select("no_tool", n, lambda r: True, 250)
    else:
        for intent in ("refusal", "unsupported"):
            select("no_tool", n//2, lambda r: r["intent"] == intent)
    rng.shuffle(rows)
    return rows


# Training needs target turns; evaluation keeps references separate from the model input.
def export_row(split, row):
    if split == "train":
        return {"messages": row["messages"], "tools": row["tools"]}
    if split == "val":
        # Validation can recover both labels from its reference conversation.
        return {
            k: v for k, v in row.items()
            if k not in ("expected_calls", "gold_diagnosis")
        }
    # Keep test references outside the conversation. Only the system and user turns remain.
    return {**row, "messages": row["messages"][:2]}


# Freeze the prompts, split counts and digests together so later runs can verify their inputs.
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (WORKSTATION / "prompts").mkdir(exist_ok=True)
    for profile in ("base", "prompt"):
        (WORKSTATION / "prompts" / f"{profile}.md").write_text(
            build_system_prompt(profile, "Qwen3-1.7B")
        )
    manifest = {"version": 6, "splits": {}, "sha256": {}}
    manifest["teacher_input_sha256"] = hashlib.sha256(
        (ROOT / "data/teacher_train.jsonl").read_bytes()
    ).hexdigest()
    pending = {}
    seen = set()
    for split in ("val", "test", "train"):
        rows = split_rows(split)
        # A new case ID alone cannot rule out a repeated question, scenario group or snapshot.
        keys = {(k, r[k]) for r in rows for k in ("case_id", "group_id")}
        keys.update(("query", r["messages"][1]["content"].lower()) for r in rows)
        keys.update(
            ("snapshot", json.dumps(r["telemetry_snapshot"], sort_keys=True))
            for r in rows
        )
        if any(
            name not in N12_TELEMETRY_TOOLS
            for r in rows
            for batch in event_batches(r["messages"])
            for name, _ in batch
        ):
            raise ValueError("Unknown tool in dataset")
        if seen & keys:
            raise ValueError(f"Cross-split overlap: {next(iter(seen & keys))[0]}")
        seen.update(keys)
        manifest["splits"][split] = {
            k: Counter(r[k] for r in rows)
            for k in ("query_type", "source", "unseen_combo")
        }
        manifest["splits"][split].update(
            cases=len(rows),
            groups=len({r["group_id"] for r in rows}),
            questions=len({r["messages"][1]["content"] for r in rows}),
            status=Counter(r["gold_diagnosis"]["status"] for r in rows),
        )
        path = OUT / f"{split}.jsonl"
        separators = None if split == "test" else (",", ":")
        payload = "".join(
            json.dumps(export_row(split, r), separators=separators) + "\n"
            for r in rows
        ).encode()
        digest = hashlib.sha256(payload).hexdigest()
        if split == "test" and (
            digest != FROZEN_TEST_SHA256 or (path.exists() and path.read_bytes() != payload)
        ):
            raise ValueError("Frozen test changed. Use a new version directory.")
        pending[path] = payload
        manifest["sha256"][split] = digest
        print(split, len(rows), manifest["splits"][split]["query_type"])
    for path, payload in pending.items():
        path.write_bytes(payload)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
