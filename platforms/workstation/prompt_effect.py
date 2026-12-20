"""Paired cluster bootstrap for Prompt v2 minus Minimal on the frozen N12 runs."""

import collections
import json
import pathlib
import random

ROOT = pathlib.Path(__file__).resolve().parents[2]

for folder in ["n12-v6-5dt9VGV0", "n12-v6-4b-8gFQKlVV"]:

    def rows(p):
        return list(
            map(
                json.loads,
                open(
                    ROOT / "results" / folder / "logs" / f"eval_predictions_{p}.jsonl"
                ),
            )
        )

    a, b = rows("base"), rows("prompt")
    for k in ["plan_ok", "e2e_strict_ok"]:
        g = collections.defaultdict(list)
        for x, y in zip(a, b, strict=True):
            assert x["case_id"] == y["case_id"] and x["group_id"] == y["group_id"]
            g[x["group_id"]].append(int(y[k]) - int(x[k]))
        assert len(a) == 400 and len(g) == 52
        v = list(g.values())
        rng = random.Random(42)
        d = sorted(
            100 * sum(map(sum, s)) / sum(map(len, s))
            for s in (rng.choices(v, k=len(v)) for _ in range(10000))
        )
        print(
            folder,
            k,
            len(v),
            collections.Counter(sum(v, [])),
            f"95% interval (pp) [{d[249]:+.2f}, {d[9749]:+.2f}]",
        )
