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
