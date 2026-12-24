"""Re-score the saved turns without a GPU and integrate the raw power trace."""
import hashlib
import json
import re
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2] / "platforms/workstation"
sys.path.insert(0, str(root / "train_scripts"))
import ablation
import paper_prompts as paper
from eval_sft import _case_steps, _aggregate

def read(path):
    return json.loads(path.read_text())

def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]

def check_power(samples, report):
    assert len(samples) == report["overall"]["samples"]
    areas = {}
    for a, b in zip(samples, samples[1:]):
        dt = b["elapsed_s"] - a["elapsed_s"]
        assert dt >= 0
        if a["phase"] != b["phase"]:
            # The monitor closes one phase and opens the next at the same timestamp.
            assert dt == 0
            continue
        phase = a["phase"]
        areas[phase] = areas.get(phase, 0) + dt * (a["power_w"] + b["power_w"]) / 2
    # The JSONL stores elapsed seconds to milliseconds rather than full precision.
    for name, joules in areas.items():
        assert abs(joules - report["phases"][name]["energy_j"]) < 2, name
    print(len(samples), "power samples,", round(sum(areas.values()), 2), "J")

def main(folder, *, neither=False, validation=False):
    logs = folder / "logs"
    data = root.parent / "data_generation/data/v6"
    manifest = read(data / "manifest.json")
    test = read(logs / "eval_summary.json")
    profiles = test["config"]["profiles"]
    zero = test["config"].get("no_system_prompt", False)
    variants = (ablation.grounding_study() if test["config"].get("grounding_study") else
                ablation.branch_study() if test["config"].get("branch_study") else
                ablation.refinement() if test["config"].get("refine") else
                ablation.prompts() if test["config"].get("ablation") else {})
    split_name = "val" if variants or validation else "test"
    if variants:
        assert profiles == list(variants) and test["config"]["split"] == "val"
        assert test["config"]["max_retries"] == 0 and not zero
    elif zero:
        assert profiles in (["base"], ["base", "lora"])
        assert test["config"]["max_retries"] == 0
    elif set(profiles) <= set(paper.METHODS):
        assert profiles and test["config"]["max_retries"] == 0
    else:
        assert profiles in (["staged"], ["base", "prompt"], ["base", "prompt", "lora"])
    if "lora" in profiles:
        training_logs = (folder.parents[1] / "n12-v6-5dt9VGV0/logs") if zero else logs
        train = read(training_logs / "train_energy_summary.json")
        assert train["dataset_sha256"] == manifest["sha256"]
        check_power(lines(training_logs / "train_power_samples.jsonl"), train["energy"])
    for split, sha in manifest["sha256"].items():
        assert hashlib.sha256((data / f"{split}.jsonl").read_bytes()).hexdigest() == sha
    assert test["dataset_sha256"] == manifest["sha256"][split_name]
    check_power(lines(logs / "eval_power_samples.jsonl"), test["energy_raw"])
    cases = lines(data / f"{split_name}.jsonl")
    assert len({c["case_id"] for c in cases}) == len(cases) == test["test_cases"]
    predictions = {}
    for name in profiles:
        profile = test["profiles"][name]
        diagnosis = None
        if variants:
            prompt = variants[name]
            rendered = (logs / f"input_{name}.txt").read_text()
            assert cases[0]["messages"][1]["content"] in rendered
            assert all(t["function"]["name"] in rendered for t in cases[0]["tools"])
            if name == "zero":
                assert rendered.startswith("<|im_start|>system\n# Tools")
            else:
                assert prompt in rendered
        elif name in paper.METHODS:
            prompt = paper.system_for(name)
            rendered = (logs / f"input_{name}.txt").read_text()
            assert cases[0]["messages"][1]["content"] in rendered
            assert "{available_functions}" not in rendered
            for tool in paper.tools_for(name, cases[0]["tools"]):
                assert json.dumps(tool["function"]["description"]) in rendered
            assert rendered.startswith("<|im_start|>tools") == (name in ("tools_role", "pfc_role"))
            if name in paper.ARRAY:
                diagnosis = (root / "prompts/diagnosis.md").read_text()
                assert hashlib.sha256(diagnosis.encode()).hexdigest() == profile["diagnosis_sha256"]
        elif name == "staged":
            assert test["config"]["max_retries"] == 0
            prompt = (root / "prompts/router.md").read_text()
            diagnosis = (root / "prompts/diagnosis.md").read_text()
            assert hashlib.sha256(diagnosis.encode()).hexdigest() == profile["diagnosis_sha256"]
        elif zero:
            # Zero removes the task instructions. Qwen still receives the available tool schemas.
            prompt = ""
            assert profile["system_prompt_chars"] == 0
            rendered = (logs / f"input_{name}.txt").read_text()
            assert rendered.startswith("<|im_start|>system\n# Tools\n")
            assert cases[0]["messages"][1]["content"] in rendered
            assert "action_code" not in rendered and "evidence_ids" not in rendered
            assert all(t["function"]["name"] in rendered for t in cases[0]["tools"])
        elif neither and name == "prompt":
            prompt = ablation.prompts()["neither"]
            assert prompt == (root / "prompts/neither.md").read_text()
        else:
            prompt = (root / "prompts" / ("prompt.md" if name == "prompt" else "base.md")).read_text()
        assert hashlib.sha256(prompt.encode()).hexdigest() == profile["system_prompt_sha256"]
        rows = lines(logs / f"eval_predictions_{name}.jsonl")
        predictions[name] = rows
        for i, (c, r) in enumerate(zip(cases, rows, strict=True)):
            case = _case_steps(c, i, prompt, diagnosis=diagnosis, method=name, max_tool_calls=test["config"]["max_tool_calls"],
                               max_retries=test["config"]["max_retries"])
            next(case)
            for turn, output in enumerate(r["turn_outputs"], 1):
                try:
                    case.send((output, 0, 0, 0))
                except StopIteration as done:
                    assert turn == len(r["turn_outputs"])
                    for k in ("case_id", "observations", "gold_status", "pred_status", "plan_ok", "e2e_strict_ok"):
                        assert done.value[k] == r[k], (name, i, k)
                    break
            else:
                raise ValueError(f"Incomplete rollout {name}: {i}")
        assert _aggregate(rows) == profile["overall"]
        print(name, len(rows), "replayed,", sum(r["e2e_strict_ok"] for r in rows), "strict successes")
    # Secondary analysis only: the original scorer ignores case in power units.
    shared = [
        i for i, group in enumerate(zip(*predictions.values(), strict=True))
        if group[0]["tool_needed"] and all(
            r["plan_ok"] and r["observations"] == group[0]["observations"] for r in group
        )
    ]
    for name, rows in predictions.items():
        passed = [r for r in rows if r["e2e_strict_ok"]]
        wrong_unit = sum(bool(re.search(r"\d\s*MW\b", r["final_raw_output"])) for r in passed)
        conditional = [r for r in rows if r["query_type"] == "conditional"]
        print(name, "same observations:", len(shared),
              "status:", sum(rows[i]["status_ok"] for i in shared),
              "strict:", sum(rows[i]["e2e_strict_ok"] for i in shared),
              "multi-call first turns on conditional cases:", sum(len(r["turn1_calls"]) > 1 for r in conditional),
              "after rejecting MW:", len(passed) - wrong_unit)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--neither", action="store_true")
    parser.add_argument("--validation", action="store_true")
    main(**vars(parser.parse_args()))
