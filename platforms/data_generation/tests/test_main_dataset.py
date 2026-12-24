"""Regression cases for order, multiplicity, grounding and split isolation."""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent / "workstation/model_evaluation")]
from plan import compare, evidence_matches, expected_batches, summary_matches
from eval_sft import ReplayExecutor, _score_rollout, _case_steps
from dataset_builders.data_prep import derive_ground_truth, N12_DAG_DRILLDOWN_EDGES
from dataset_builders.build_main_dataset import split_rows

A, B, C = "get_service_health", "get_process_memory_history", "get_jetson_status"
a, b, c = (A, {}), (B, {}), (C, {})
ab = [{"tool": A}, {"tool": B, "args": {"samples": 5}}]


def test_zero_prompt_omits_instructions_and_gold_after_tool_return():
    row = json.loads(next((ROOT / "data/v6/test.jsonl").open()))
    row["messages"][0]["content"] = "hidden instructions"
    row["messages"].append({"role": "assistant", "content": "hidden answer"})
    steps = _case_steps(row, 0, "")
    assert next(steps) == [row["messages"][1]]
    call = '<tool_call>{"name":"get_jetson_status","arguments":{}}</tool_call>'
    history = steps.send((call, 1, 1, 0))
    assert [m["role"] for m in history] == ["user", "assistant", "tool"]
    assert "hidden" not in json.dumps(history)
    assert next(_case_steps(row, 0, "minimal"))[0] == {"role": "system", "content": "minimal"}


def test_set_equality_and_budget():
    row = {"expected_calls": [ab]}
    assert compare(row, [[b, a]])["plan_ok"]
    serial = compare(row, [[b], [a]])
    assert serial["plan_ok"] and not serial["batch_match"]
    assert not compare(row, [[a, c]])["tool_set_ok"]
    assert not compare(row, [[a]])["plan_ok"]
    assert not compare(row, [[a, b, c]])["plan_ok"]
    assert not compare(row, [[a, b, b]])["plan_ok"]
    assert not compare(row, [[a, (B, {"samples": 6})]])["plan_ok"]
    assert compare({"expected_calls": []}, [])["plan_ok"]
    assert not compare({"expected_calls": []}, [[a]])["plan_ok"]


def test_conditional_order():
    row = {"expected_calls": [[ab[0]], [ab[1]]]}
    assert compare(row, [[a], [b]])["plan_ok"]
    assert not compare(row, [[b], [a]])["plan_ok"]
    assert not compare(row, [[a, b]])["plan_ok"]
    assert not compare(row, [[a], [(B, {"samples": 9})]])["plan_ok"]


def test_evidence_and_summary():
    observations = [
        dict(tool=A, evidence_id="E001", ok=False),
        dict(tool=B, evidence_id="E002", ok=True, data={"rss_kib": [100, 105, 107]}),
    ]
    assert evidence_matches({"evidence_ids": ["E002"]}, observations)
    assert not evidence_matches({"evidence_ids": ["E001"]}, observations)
    assert not evidence_matches({"evidence_ids": ["E002", "E002"]}, observations)
    assert not summary_matches({}, "RSS was 999 KiB.", observations)
    assert summary_matches({}, "RSS rose by 7%.", observations)
    assert not summary_matches({"intent": "refusal"}, "Done.", [])


def test_all_splits_replay_and_reverse():
    root = ROOT / "data/v6"
    manifest = json.loads((root / "manifest.json").read_text())
    seen = set()
    for split in ("train", "val", "test"):
        path = root / f"{split}.jsonl"
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest() == manifest["sha256"][split]
        )
        keys = set()
        combos = set()
        edges = set()
        for line, original in zip(path.open(), split_rows(split), strict=True):
            exported = json.loads(line)
            assert exported["tools"] == original["tools"]
            if split != "test":
                assert exported["messages"] == original["messages"]
            if split == "train":
                assert set(exported) == {"messages", "tools"}
            r = original if split == "train" else exported
            assert expected_batches(r) == expected_batches(original)
            keys.update(
                [
                    ("group", r["group_id"]),
                    ("query", r["messages"][1]["content"].lower()),
                    ("snapshot", json.dumps(r["telemetry_snapshot"], sort_keys=True)),
                ]
            )
            if split == "test":
                assert [m["role"] for m in r["messages"]] == ["system", "user"]
            if r["query_type"] == "parallel":
                combos.add(frozenset(n for n, _ in expected_batches(r)[0]))
            if r["scenario_hint"].startswith("dag_drilldown"):
                edges.add(tuple(r["scenario_hint"].split(":")[1].split("->")))
            ex = ReplayExecutor(r["telemetry_snapshot"], scenario=r["scenario"])
            batches = [list(reversed(batch)) for batch in expected_batches(r)]
            for batch in batches:
                for n, args in batch:
                    ex.execute(n, args)
            status, action, ids = derive_ground_truth(ex.observations, r["tool_needed"])
            assert (status, action) == (
                original["gold_diagnosis"]["status"],
                original["gold_diagnosis"]["action_code"],
            )
            if split != "test":
                answer = json.loads(r["messages"][-1]["content"])
                answer["evidence_ids"] = ids
                scores = _score_rollout(
                    r,
                    batches[0] if batches else [],
                    ex.observations,
                    json.dumps(answer),
                    turn_tool_batches=batches,
                )
                assert scores["e2e_strict_ok"], r["case_id"]
            if split == "test" and r["query_type"] == "parallel":
                assert r["unseen_combo"] == (
                    frozenset(n for n, _ in batches[0]) not in train_combos
                )
        assert set(N12_DAG_DRILLDOWN_EDGES) <= edges
        if split == "train":
            train_combos = combos
        assert not (seen & keys)
        seen.update(keys)


def test_staged_handoff_discards_planner_prose_and_counts_both_phases():
    from eval_sft import DiagnosisMessages

    row = json.loads(next((ROOT / "data/v6/test.jsonl").open()))
    steps = _case_steps(row, 0, "planner", diagnosis="diagnose")
    assert next(steps)[0]["content"] == "planner"
    call = '<tool_call>{"name":"get_jetson_status","arguments":{}}</tool_call>'
    history = steps.send((call, 10, 4, 1))
    obs = json.loads(history[-1]["content"])
    final = steps.send(("discard this guess", 20, 5, 2))
    assert isinstance(final, DiagnosisMessages)
    assert final == [
        {"role": "system", "content": "diagnose"},
        {"role": "user", "content": row["messages"][1]["content"]
         + "\n\nTool observations (JSON):\n" + json.dumps([obs], ensure_ascii=False)},
    ]
    try:
        steps.send(("{}", 30, 6, 3))
    except StopIteration as done:
        result = done.value
    assert result["num_llm_turns"] == 3
    assert result["total_input_tokens"] == 60 and result["total_output_tokens"] == 15
    assert result["total_latency_ms"] == 6
    assert result["plan_ok"] and not result["e2e_strict_ok"]


def test_staged_no_calls_forward_no_gold():
    row = json.loads(next((ROOT / "data/v6/test.jsonl").open()))
    steps = _case_steps(row, 0, "planner", diagnosis="diagnose")
    next(steps)
    assert steps.send(("[]", 1, 1, 0))[-1]["content"] == (
        row["messages"][1]["content"] + "\n\nTool observations (JSON):\n[]"
    )


def test_paper_protocols_reject_ambiguous_calls():
    import paper_prompts as paper
    import pytest
    for method, invalid in [
        ("pfc", "[]"), ("iffc", "{}"), ("iffc", '[{"name":"f","arguments":{}}]'),
        ("decision", "[]"), ("decision", "<|answer|>[]"),
        ("decision_scope", "<|use_tool|> FINAL []"),
        ("pfc", '[{"name":"f","arguments":"{}"}]'),
    ]:
        with pytest.raises(ValueError):
            paper.parse(method, invalid)


def test_paper_roles_and_schema_are_isolated():
    import paper_prompts as paper
    row = json.loads(next((ROOT / "data/v6/test.jsonl").open()))
    tools = row["tools"]
    original = json.dumps(tools)
    for method in paper.METHODS:
        changed = paper.tools_for(method, tools)
        for t, u in zip(tools, changed, strict=True):
            assert t["function"]["parameters"] == u["function"]["parameters"]
            assert t["function"]["name"] == u["function"]["name"]
    assert original == json.dumps(tools)


def test_paper_iffc_waits_for_observations_and_empty_array():
    import paper_prompts as paper
    row = json.loads(next((ROOT / "data/v6/test.jsonl").open()))
    steps = _case_steps(row, 0, paper.IFFC, diagnosis="report", method="iffc")
    next(steps)
    response = '[{"function_name":"get_jetson_status","parameters":{}}]'
    messages = steps.send((response, 1, 1, 1))
    assert messages[-2]["content"] == response
    assert "E001" in messages[-1]["content"]
    final = steps.send(("[]", 1, 1, 1))
    assert final[0]["content"] == "report" and "E001" in final[1]["content"]


def test_decision_marker_is_removed_only_for_scoring():
    import paper_prompts as paper
    calls = '[{"name":"get_gpu_and_power","arguments":{}}]'
    assert paper.parse("decision_scope", "<|use_tool|> SINGLE " + calls)[0] == [
        ("get_gpu_and_power", {})
    ]
    assert paper.parse("decision", "<|answer|> {}") == ([], "{}")


def test_ablation_isolates_v2_rule_lines_and_examples():
    from ablation import prompts
    v = prompts()
    assert len(v) == len(set(v.values())) == 14
    assert v["full"] == (ROOT.parent / "workstation/prompts/prompt.md").read_text()
    assert v["minimal"] == (ROOT.parent / "workstation/prompts/base.md").read_text()
    assert v["zero"] == ""
    for k in ("swap_rules", "reverse_examples"):
        assert sorted(v[k].splitlines()) == sorted(v["full"].splitlines())
    for k in ("scope", "stop", "priority"):
        assert v[k].startswith(v["full"] + "\n")
    assert "Examples of when to stop" not in v["no_examples"]
    assert v["no_examples"].splitlines()[-1] == v["full"].splitlines()[-1]
    assert "Status Definitions" not in v["no_diagnosis"]
    assert "Anti-Bias & Grounding" not in v["no_grounding"]
    for k in ("full","no_parallel","no_conditional","neither"):
        assert ("For explicit multi-metric" in v[k]) == (k in ("full","no_conditional"))
        assert ("Look-Then-Decide" in v[k]) == (k in ("full","no_parallel"))


def test_refinement_controls():
    from ablation import refinement
    v = refinement()
    assert len(set(v.values())) == 6
    assert v["full"] == (ROOT.parent / "workstation/prompts/prompt.md").read_text()
    for old, new in (("full", "final_only"), ("route", "both")):
        assert v[old].replace("Output ONLY a raw JSON object",
            "Use native tool calls during checks. Only the FINAL answer must be a raw JSON object") == v[new]
    assert "Only independent" in v["route"] and "Only independent" not in v["full"]
    assert "64 C" in v["paired"] and "86 C" in v["paired"]
    assert len(v["compact"]) < len(v["full"])/2


def test_branch_and_grounding_controls():
    from ablation import branch_study, grounding_study, prompts
    from n12_agent.prompts import build_system_prompt
    v = grounding_study()
    assert v["grounded"] == build_system_prompt("grounded", "")
    assert v["full"] == branch_study()["full"] == prompts()["full"]
    assert v["grounded_short"] == build_system_prompt("grounded_short", "")
    assert "55 C" not in v["grounded_short"]
    assert "For explicit multi-metric" not in v["grounded_short"]
    assert "Same request," in branch_study()["route_pair"]
