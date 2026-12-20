"""Separate wrong tool selection, argument errors and branch errors on paired scenarios."""
import json
from collections import Counter, defaultdict
from statistics import mean
from conditional_report import FT, RESULTS, error, expected_batches, read

OUT = RESULTS / "follow-80G4wjLA"


def breakdown(rows, cases):
    assert rows.keys() == cases.keys()
    counts, confusions = Counter(), Counter()
    sides = Counter()
    grouped = defaultdict(list)
    failures = Counter()
    for key, case in cases.items():
        if case["query_type"] != "conditional":
            continue
        row = rows[key]
        gold = expected_batches(case)
        text = case["messages"][1]["content"]
        grouped[text].append(row["e2e_strict_ok"])
        kind = error(row, case)
        if kind == "first":
            failures[text] += 1
            want = gold[0][0][0]
            got = row["turn_batches"][0][0][0]
            kind = "arguments" if got == want else "tool"
            confusions[f"{want} -> {got}"] += 1
        counts[kind] += 1
        side = "continue" if len(gold) > 1 else "stop"
        sides[side] += 1
        if row["e2e_strict_ok"]:
            sides[side + "_success"] += 1
    assert sides["continue"] == sides["stop"] == 100
    return dict(counts=counts, first_confusions=confusions, sides=sides,
                unique_requests=len(grouped), first_by_request=failures,
                request_macro_success=mean(mean(scores) for scores in grouped.values()))


if __name__ == "__main__":
    cases = read(FT / "data/conditional-v1/holdout.jsonl")
    result = {p.stem: breakdown(read(p), cases) for p in sorted((OUT / "eval").glob("holdout-*.jsonl"))}
    (OUT / "errors.json").write_text(json.dumps(result, indent=2) + "\n")
    for key, values in result.items():
        print(key, values["counts"], values["sides"])
