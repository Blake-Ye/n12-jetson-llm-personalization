"""Fixed validation-only interventions. No access to labels or tool outputs."""

from pathlib import Path


def prompts():
    folder = Path(__file__).resolve().parents[1] / "prompts"
    full = (folder / "prompt.md").read_text()
    parts = full.split("\n\n")
    if (
        len(parts) != 9
        or not parts[2].startswith("Status Definitions")
        or not parts[3].startswith("Anti-Bias")
    ):
        raise ValueError("Review v2 section boundaries")
    parallel, conditional = parts[4].splitlines()[3:5]
    if not parallel.startswith("- For explicit multi") or not conditional.startswith(
        "- Conditional"
    ):
        raise ValueError("Review v2 rule boundaries")

    def omit(*lines):
        text = full
        for line in lines:
            assert text.count(line) == 1
            text = text.replace(line + "\n", "")
        return text

    header, first = parts[5].split("\n", 1)
    rev = "\n\n".join(parts[:5] + [header + "\n" + parts[7], parts[6], first, parts[8]])
    return {
        "zero": "",
        "minimal": (folder / "base.md").read_text(),
        "full": full,
        "no_diagnosis": omit(parts[2] + "\n"),
        "no_grounding": omit(parts[3] + "\n"),
        "no_parallel": omit(parallel),
        "no_conditional": omit(conditional),
        "neither": omit(parallel, conditional),
        "no_examples": "\n\n".join(parts[:5] + parts[8:]),
        "priority": full
        + "\nConditional dependencies override parallel execution. Only independent checks may run together. Wait for the prerequisite observation before deciding whether its dependent check is needed.",
        "stop": full
        + "\nOnce the requested checks have returned, stop. An abnormal reading never authorizes more checks. Never retry a failed tool. Return the final diagnosis immediately.",
        "scope": full
        + "\nUse only the minimum telemetry explicitly requested. Tool availability does not expand the request. Omit unrelated checks even if they might be helpful.",
        "reverse_examples": rev,
        "swap_rules": full.replace(
            parallel + "\n" + conditional, conditional + "\n" + parallel
        ),
    }


def refinement():
    """Fixed 2x2 followed by paired branches and a compact alternative."""
    full = prompts()["full"]
    parallel, conditional = full.split("\n\n")[4].splitlines()[3:5]
    routing = """- If a check depends on another result, call only the prerequisite first. Wait for its result. Call the follow-up only if the stated condition holds. Otherwise answer now.
- Only independent, unconditional checks can run in parallel. Use one call when a single tool covers multiple requested metrics."""
    fmt = "Use native tool calls during checks. Only the FINAL answer must be a raw JSON object"
    def final(text):
        return text.replace("Output ONLY a raw JSON object", fmt)
    route = full.replace(parallel + "\n" + conditional, routing)
    both = final(route)
    pair = """Same request, two possible observations:
User: Check temperature. If it is at least 80 C, list the top 3 processes by CPU.
First call: get_jetson_status()
If temperature is 64 C: finish with the diagnosis now.
If temperature is 86 C: call get_top_processes(by="cpu", limit=3), then finish.
"""
    paired = both.replace("Examples of when to stop:", pair + "\nExamples of when to stop:")
    compact = (Path(__file__).resolve().parents[1] / "prompts/compact.md").read_text()
    return dict(full=full, route=route, final_only=final(full), both=both,
                paired=paired, compact=compact)


def branch_study():
    """Independent GPU control: vary demonstrations without changing the JSON rule."""
    v = refinement()
    example = v["paired"].split("Same request,", 1)[1].split("Examples of when", 1)[0]
    route_pair = v["route"].replace("Examples of when", "Same request," + example + "Examples of when")
    short = prompts()["neither"].replace("Examples of when to stop:",
        "A conditional request is sequential. Read the first result before deciding on a second call. "
        "Only batch independent checks.\n\nExamples of when to stop:")
    return {"full": v["full"], "route_pair": route_pair, "short_rule": short}


def grounding_study():
    v = prompts()
    grounded = (Path(__file__).resolve().parents[1]/"prompts/grounded.md").read_text()
    before, after = v["full"].split("Examples of when to stop:")
    assert grounded.startswith(before)
    assert v["neither"].endswith(after)
    return {"full": v["full"], "grounded": grounded,
            "grounded_short": v["neither"].replace(after, grounded.split("Examples of when to stop:")[1])}
