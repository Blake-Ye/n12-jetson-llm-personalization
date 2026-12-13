"""V3 challenger boundary, parallel-scoring, parser, ReplayExecutor, and energy regression tests (100% offline)."""

from __future__ import annotations

import contextlib
import json
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest

REPO_FT_DIR = Path(__file__).resolve().parents[1]
TRAIN_SCRIPTS_DIR = REPO_FT_DIR / "train_scripts"
if str(TRAIN_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIN_SCRIPTS_DIR))

import energy_monitor  # noqa: E402
import eval_sft  # noqa: E402
import train_lora  # noqa: E402


SIX_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": f"Tool {name}",
            "parameters": {"type": "object", "properties": {}},
        },
    }
    for name in sorted(eval_sft.EXPECTED_TOOL_NAMES)
]


# ---------------------------------------------------------------------------
# 1. Tool-call & DiagnosisOutput parser boundary probes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw_text",
    [
        '<tool_call>{"name": "get_jetson_status", "arguments": {}}</tool_call><tool_call>{bad}</tool_call>',
        '<tool_call>{"name": "get_jetson_status", "arguments": null}</tool_call>',
        '<tool_call>{"name": "get_jetson_status", "arguments": []}</tool_call>',
        '<tool_call>{"name": "get_jetson_status", "arguments": "null"}</tool_call>',
        '<tool_call>{"name": "get_jetson_status", "arguments": "[1, 2]"}</tool_call>',
        "<tool_call>   </tool_call>",
    ],
)
def test_parse_qwen3_tool_calls_rejects_malformed_and_invalid_argument_shapes(raw_text: str) -> None:
    assert eval_sft._parse_qwen3_tool_calls(raw_text) == []


def test_parse_qwen3_tool_calls_missing_arguments_defaults_to_empty_dict_and_handles_think_prefix() -> None:
    no_args = '<tool_call>{"name": "get_jetson_status"}</tool_call>'
    assert eval_sft._parse_qwen3_tool_calls(no_args) == [("get_jetson_status", {})]

    with_think = '<think>hmm</think>\n<tool_call>{"name": "get_jetson_status", "arguments": {}}</tool_call>'
    assert eval_sft._parse_qwen3_tool_calls(with_think) == [("get_jetson_status", {})]


@pytest.mark.parametrize(
    ("raw_text", "exp_strict", "exp_parsed"),
    [
        # Valid strict raw JSON
        (
            '{"status": "healthy", "action_code": "none", "evidence_ids": ["E001"], "summary": "OK."}<|im_end|>',
            True,
            True,
        ),
        # Valid fenced JSON fallback
        (
            'Diagnosis:\n```json\n{"status": "info", "action_code": "none", "evidence_ids": [], "summary": "Read-only."}\n```',
            False,
            True,
        ),
        # Valid embedded JSON fallback with surrounding prose
        (
            'Result: {"status": "unresolved", "action_code": "collect_more_data", "evidence_ids": [], "summary": "Probe down."} done.',
            False,
            True,
        ),
        # Contaminated with <tool_call> tag -> rejected
        (
            '<tool_call>{"name": "get_jetson_status"}</tool_call>{"status": "healthy", "action_code": "none", "evidence_ids": [], "summary": "x"}',
            False,
            False,
        ),
        # Invalid status
        (
            '{"status": "broken", "action_code": "none", "evidence_ids": [], "summary": "x"}',
            False,
            False,
        ),
        # Invalid action_code
        (
            '{"status": "info", "action_code": "restart_service", "evidence_ids": [], "summary": "x"}',
            False,
            False,
        ),
        # Blank summary
        (
            '{"status": "info", "action_code": "none", "evidence_ids": [], "summary": "   "}',
            False,
            False,
        ),
        # Non-list or non-string evidence_ids
        (
            '{"status": "info", "action_code": "none", "evidence_ids": null, "summary": "x"}',
            False,
            False,
        ),
        (
            '{"status": "info", "action_code": "none", "evidence_ids": [123], "summary": "x"}',
            False,
            False,
        ),
    ],
)
def test_parse_diagnosis_json_boundary_cases(raw_text: str, exp_strict: bool, exp_parsed: bool) -> None:
    _, strict_ok, parsed_ok = eval_sft._parse_diagnosis_json(raw_text)
    assert strict_ok is exp_strict
    assert parsed_ok is exp_parsed


def test_norm_call_does_not_mutate_input_args() -> None:
    orig_args = {"by": "rss"}
    name, normed = eval_sft._norm_call("get_top_processes", orig_args)

    assert name == "get_top_processes"
    assert normed == {"by": "rss", "limit": 5}
    assert orig_args == {"by": "rss"}

    orig_logs: dict[str, Any] = {}
    name2, normed2 = eval_sft._norm_call("get_service_logs_tail", orig_logs)
    assert name2 == "get_service_logs_tail"
    assert normed2 == {"lines": 20}
    assert orig_logs == {}


# ---------------------------------------------------------------------------
# 2. ReplayExecutor & closed-loop parallel scoring boundary probes
# ---------------------------------------------------------------------------


def test_replay_executor_parameter_validation_unavailable_and_legacy_rejection() -> None:
    ex = eval_sft.ReplayExecutor(
        {
            "scenario": "healthy",
            "service_health": {"ok": False, "error": "Health port is unconfigured"},
            "checks": {"gpu_and_power": {"ok": True, "data": {"power_mode": "MAXN"}}},
            "unavailable_tools": {"get_service_logs_tail": "log path unconfigured"},
        }
    )

    # Short check-name ok=False override works on atomic call
    o1 = ex.execute("get_service_health", {})
    assert o1["evidence_id"] == "E001"
    assert o1["ok"] is False
    assert "Health port is unconfigured" in o1["error"]

    # Nested checks ok=True data override merges cleanly
    o2 = ex.execute("get_gpu_and_power", {})
    assert o2["evidence_id"] == "E002"
    assert o2["ok"] is True
    assert o2["data"]["power_mode"] == "MAXN"

    # unavailable_tools dict error
    o3 = ex.execute("get_service_logs_tail", {"lines": 20})
    assert o3["ok"] is False
    assert "log path unconfigured" in o3["error"]

    # Bool passed where int expected -> rejected cleanly with ok=False
    assert ex.execute("get_process_memory_history", {"samples": True})["ok"] is False

    # Out-of-range limit / invalid sort key / out-of-range log lines -> ok=False
    assert ex.execute("get_top_processes", {"by": "cpu", "limit": 99})["ok"] is False
    assert ex.execute("get_top_processes", {"by": "disk", "limit": 3})["ok"] is False
    assert ex.execute("get_service_logs_tail", {"lines": 5})["ok"] is False

    # Removed / legacy tools -> ok=False
    for removed in (
        "get_process_cpu_history",
        "get_network_status",
        "get_storage_and_swap_io",
        "get_kernel_errors_tail",
        "collect_service_diagnostics",
        "final_result",
    ):
        o_rem = ex.execute(removed, {})
        assert o_rem["ok"] is False
        assert f"Unknown tool: {removed}" in o_rem["error"]

    assert ex.ok_evidence_ids == {"E002"}


def test_parallel_turn1_scoring_order_insensitive_and_multiset_boundaries() -> None:
    row_parallel = {
        "query_type": "hard",
        "tool_needed": True,
        "tools": SIX_TOOLS,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Check top CPU/RAM processes, GPU power, and service logs"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "get_top_processes", "arguments": '{"by": "cpu", "limit": 5}'}},
                    {"id": "c2", "type": "function", "function": {"name": "get_top_processes", "arguments": '{"by": "rss", "limit": 5}'}},
                    {"id": "c3", "type": "function", "function": {"name": "get_gpu_and_power", "arguments": "{}"}},
                    {"id": "c4", "type": "function", "function": {"name": "get_service_logs_tail", "arguments": '{"lines": 20}'}},
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "name": "get_top_processes", "content": "{}"},
            {"role": "tool", "tool_call_id": "c2", "name": "get_top_processes", "content": "{}"},
            {"role": "tool", "tool_call_id": "c3", "name": "get_gpu_and_power", "content": "{}"},
            {"role": "tool", "tool_call_id": "c4", "name": "get_service_logs_tail", "content": "{}"},
            {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "status": "high_load",
                        "action_code": "inspect_hardware",
                        "evidence_ids": ["E001", "E002", "E003", "E004"],
                        "summary": "High load.",
                    }
                ),
            },
        ],
        "gold_diagnosis": {
            "status": "high_load",
            "action_code": "inspect_hardware",
            "evidence_ids": ["E001", "E002", "E003", "E004"],
        },
    }

    obs_ok = [
        {"evidence_id": "E001", "tool": "get_service_logs_tail", "ok": True, "data": {}},
        {"evidence_id": "E002", "tool": "get_top_processes", "ok": True, "data": {}},
        {"evidence_id": "E003", "tool": "get_gpu_and_power", "ok": True, "data": {}},
        {"evidence_id": "E004", "tool": "get_top_processes", "ok": True, "data": {}},
    ]
    diag_ok = json.dumps(
        {
            "status": "high_load",
            "action_code": "inspect_hardware",
            "evidence_ids": ["E001", "E002", "E003", "E004"],
            "summary": "High load across CPU and GPU.",
        }
    )

    # 1) All 4 parallel calls in permuted order with omitted defaults -> exact match!
    sc_perm = eval_sft._score_rollout(
        row_parallel,
        [
            ("get_service_logs_tail", {}),
            ("get_top_processes", {"by": "rss"}),
            ("get_gpu_and_power", {}),
            ("get_top_processes", {}),
        ],
        obs_ok,
        diag_ok,
    )
    assert sc_perm["t1_timing_ok"] is True
    assert sc_perm["t1_tool_ok"] is True
    assert sc_perm["t1_exact_call_ok"] is True
    assert sc_perm["e2e_exact_ok"] is True

    # 2) Same 4 tool names in permuted order, but wrong arg (lines=30 instead of 20) -> t1_tool_ok=True, t1_exact=False
    sc_wrong_arg = eval_sft._score_rollout(
        row_parallel,
        [
            ("get_service_logs_tail", {"lines": 30}),
            ("get_top_processes", {"by": "rss", "limit": 5}),
            ("get_gpu_and_power", {}),
            ("get_top_processes", {"by": "cpu", "limit": 5}),
        ],
        obs_ok,
        diag_ok,
    )
    assert sc_wrong_arg["t1_tool_ok"] is True
    assert sc_wrong_arg["t1_exact_call_ok"] is False

    # 3) Missing one parallel call (3 instead of 4) -> t1_tool_ok=False, t1_exact_call_ok=False
    sc_missing = eval_sft._score_rollout(
        row_parallel,
        [
            ("get_service_logs_tail", {"lines": 20}),
            ("get_top_processes", {"by": "cpu", "limit": 5}),
            ("get_gpu_and_power", {}),
        ],
        obs_ok[:3],
        diag_ok,
    )
    assert sc_missing["t1_tool_ok"] is False
    assert sc_missing["t1_exact_call_ok"] is False

    # 4) Legacy collect_service_diagnostics emitted on Turn 1 -> t1_timing_ok=False, t1_tool_ok=False
    sc_legacy = eval_sft._score_rollout(
        row_parallel,
        [("collect_service_diagnostics", {"checks": ["service_health"]})],
        [{"evidence_id": "E001", "tool": "collect_service_diagnostics", "ok": False, "data": {}}],
        diag_ok,
    )
    assert sc_legacy["t1_timing_ok"] is False
    assert sc_legacy["t1_tool_ok"] is False
    assert sc_legacy["t1_exact_call_ok"] is False


def test_score_rollout_boundary_cases() -> None:
    row_tool = {
        "query_type": "easy",
        "tool_needed": True,
        "tools": SIX_TOOLS,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Check health"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_service_health", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "c1", "name": "get_service_health", "content": "{}"},
            {
                "role": "assistant",
                "content": json.dumps({"status": "healthy", "action_code": "none", "evidence_ids": ["E001"], "summary": "OK."}),
            },
        ],
        "gold_diagnosis": {"status": "healthy", "action_code": "none", "evidence_ids": ["E001"]},
    }

    # 1) Citing failed ok=False evidence alongside ok=True evidence -> evidence_ok=False
    obs_mixed = [
        {"evidence_id": "E001", "tool": "get_service_health", "ok": False, "data": {}, "error": "down"},
        {"evidence_id": "E002", "tool": "get_jetson_status", "ok": True, "data": {}},
    ]
    sc_bad_eid = eval_sft._score_rollout(
        row_tool,
        [("get_service_health", {})],
        obs_mixed,
        json.dumps({"status": "healthy", "action_code": "none", "evidence_ids": ["E001", "E002"], "summary": "OK."}),
    )
    assert sc_bad_eid["evidence_ok"] is False
    assert sc_bad_eid["e2e_exact_ok"] is False

    # 2) Budget exhausted -> e2e_exact_ok=False even if text looks like JSON
    sc_budget = eval_sft._score_rollout(
        row_tool,
        [("get_service_health", {})],
        [{"evidence_id": "E001", "tool": "get_service_health", "ok": True, "data": {}}],
        json.dumps({"status": "healthy", "action_code": "none", "evidence_ids": ["E001"], "summary": "OK."}),
        budget_exhausted=True,
    )
    assert sc_budget["e2e_exact_ok"] is False
    assert sc_budget["budget_exhausted"] is True

    # 3) Guessing unresolved on tool_needed=True with ZERO tool calls -> evidence_ok=False & e2e_exact_ok=False
    row_unres = dict(row_tool)
    row_unres["gold_diagnosis"] = {"status": "unresolved", "action_code": "collect_more_data", "evidence_ids": []}
    sc_zero_unres = eval_sft._score_rollout(
        row_unres,
        [],
        [],
        json.dumps({"status": "unresolved", "action_code": "collect_more_data", "evidence_ids": [], "summary": "Unsure."}),
    )
    assert sc_zero_unres["evidence_ok"] is False
    assert sc_zero_unres["e2e_exact_ok"] is False


def test_closed_loop_max_tool_calls_budget_cap_and_optional_retry() -> None:
    """Verify --max-tool-calls stops runaway tool loops and --max-retries repairs malformed final JSON."""
    row = {
        "query_type": "easy",
        "tool_needed": True,
        "scenario": "healthy",
        "tools": SIX_TOOLS,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Check jetson status"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_jetson_status", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "c1", "name": "get_jetson_status", "content": "{}"},
            {
                "role": "assistant",
                "content": json.dumps({"status": "healthy", "action_code": "none", "evidence_ids": ["E001"], "summary": "OK."}),
            },
        ],
        "telemetry_snapshot": {"scenario": "healthy"},
        "gold_diagnosis": {"status": "healthy", "action_code": "none", "evidence_ids": ["E001"]},
    }

    fake_torch = types.SimpleNamespace(no_grad=contextlib.nullcontext)

    class _Mini1D:
        def __init__(self, seq: list[int]) -> None:
            self.seq = seq

        @property
        def shape(self) -> tuple[int, ...]:
            return (len(self.seq),)

        def __getitem__(self, sl: slice) -> _Mini1D:
            return _Mini1D(self.seq[sl])

    class _MiniTensor:
        def __init__(self, seq: list[int]) -> None:
            self.seq = seq

        @property
        def shape(self) -> tuple[int, ...]:
            return (1, len(self.seq))

        def __getitem__(self, idx: int) -> _Mini1D:
            return _Mini1D(self.seq)

        def to(self, _d: Any) -> _MiniTensor:
            return self

    class _MiniInputs(dict):
        def to(self, _d: Any) -> _MiniInputs:
            return self

    class _MiniModel:
        device = "cpu"

        def generate(self, **kwargs: Any) -> _MiniTensor:
            in_len = kwargs["input_ids"].shape[1]
            return _MiniTensor([0] * (in_len + 2))

    # A) Runaway tool loop hits max_tool_calls=2
    outputs_loop = iter(
        [
            '<tool_call>{"name": "get_jetson_status", "arguments": {}}</tool_call>',
            '<tool_call>{"name": "get_service_health", "arguments": {}}</tool_call>',
            '<tool_call>{"name": "get_gpu_and_power", "arguments": {}}</tool_call>',
        ]
    )

    class _MiniTok:
        eos_token_id = 151645
        pad_token_id = 151643

        def __init__(self, it: Any) -> None:
            self._it = it

        def apply_chat_template(self, messages: Any, **kwargs: Any) -> str:
            return str(len(messages))

        def __call__(self, text: str, return_tensors: str = "pt") -> _MiniInputs:
            return _MiniInputs({"input_ids": _MiniTensor([1, 2, 3])})

        def decode(self, _ids: Any, skip_special_tokens: bool = False) -> str:
            return next(self._it)

    rec_cap = eval_sft._run_closed_loop_case(
        row, 0, "sys", _MiniModel(), _MiniTok(outputs_loop), fake_torch, max_tool_calls=2, max_retries=0
    )
    assert rec_cap["num_tool_calls"] == 2
    assert rec_cap["budget_exhausted"] is True
    assert rec_cap["e2e_exact_ok"] is False

    # B) Optional max_retries=1 recovers from malformed Turn-2 prose
    outputs_retry = iter(
        [
            '<tool_call>{"name": "get_jetson_status", "arguments": {}}</tool_call>',
            "Everything looks fine!",
            '{"status": "healthy", "action_code": "none", "evidence_ids": ["E001"], "summary": "Healthy board."}',
        ]
    )
    rec_retry = eval_sft._run_closed_loop_case(
        row, 0, "sys", _MiniModel(), _MiniTok(outputs_retry), fake_torch, max_tool_calls=5, max_retries=1
    )
    assert rec_retry["retries_used"] == 1
    assert rec_retry["e2e_exact_ok"] is True


# ---------------------------------------------------------------------------
# 3. Energy monitor jitter, non-monotonic dt, fallback boundary, and N/A resilience
# ---------------------------------------------------------------------------


def test_gpu_energy_monitor_handles_jitter_and_non_monotonic_timestamps() -> None:
    mon = energy_monitor.GpuEnergyMonitor(gpu_index=0, sample_interval_s=0.5)
    # t=0 (100W) -> t=0.5 (100W): dt=0.5, +50J
    # t=0.5 -> t=0.5 (duplicate ts, dt=0): skipped
    # t=0.5 -> t=0.4 (clock rollback, dt=-0.1): skipped
    # t=0.4 (100W) -> t=1.4 (200W): dt=1.0, 0.5*(100+200)*1.0 = +150J
    mon._samples = [
        {"mono_t": 0.0, "phase": "train", "power_w": 100.0, "mem_used_mib": 1000.0, "temp_c": 50.0},
        {"mono_t": 0.5, "phase": "train", "power_w": 100.0, "mem_used_mib": 1000.0, "temp_c": 50.0},
        {"mono_t": 0.5, "phase": "train", "power_w": 150.0, "mem_used_mib": 1000.0, "temp_c": 51.0},
        {"mono_t": 0.4, "phase": "train", "power_w": 100.0, "mem_used_mib": 1000.0, "temp_c": 51.0},
        {"mono_t": 1.4, "phase": "train", "power_w": 200.0, "mem_used_mib": 2000.0, "temp_c": 55.0},
    ]
    rep = mon.summarize()
    assert rep["overall"]["duration_s"] == 1.5
    assert rep["overall"]["energy_j"] == 200.0
    assert rep["phases"]["train"]["energy_j"] == 200.0
    assert rep["phases"]["train"]["net_dynamic_energy_j"] is None  # no idle_baseline


def test_gpu_energy_monitor_poll_once_handles_na_and_subprocess_error(monkeypatch: pytest.MonkeyPatch) -> None:
    mon = energy_monitor.GpuEnergyMonitor(gpu_index=0)

    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "[N/A], 0, 500, 40\n")
    assert mon._poll_once() is None

    def _raise(*a: Any, **kw: Any) -> str:
        raise subprocess.CalledProcessError(returncode=1, cmd="nvidia-smi")

    monkeypatch.setattr(subprocess, "check_output", _raise)
    assert mon._poll_once() is None


def test_train_lora_post_eos_masking_handles_missing_eos_and_truncation(tmp_path: Path) -> None:
    row = {
        "query_type": "no_tool",
        "tool_needed": False,
        "tools": SIX_TOOLS,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": '{"status":"info","action_code":"none","evidence_ids":[],"summary":"hi"}'},
        ],
    }
    p = tmp_path / "split.jsonl"
    p.write_text(json.dumps(row) + "\n", encoding="utf-8")

    class _NoEosTok:
        eos_token_id = 999

        def apply_chat_template(self, messages: Any, **kwargs: Any) -> str:
            return "PPPP" if kwargs.get("add_generation_prompt") else "PPPPABCDEFGH"

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [ord(c) for c in text]

    # Truncated to max_length=7 -> 4 prompt (-100) + 3 supervised assistant tokens
    rendered, stats = train_lora._load_rendered_split(p, _NoEosTok(), max_length=7)
    assert stats["truncated_turns"] == 1
    assert stats["masked_post_eos_tokens"] == 0
    assert rendered[0]["labels"] == [-100, -100, -100, -100, ord("A"), ord("B"), ord("C")]


def test_eval_sft_dag_drilldown_penalizes_skipped_turn2_and_early_stop_penalizes_overcall() -> None:
    drill_row = {
        "query_type": "hard",
        "tool_needed": True,
        "scenario_hint": "dag_drilldown:get_service_health->get_service_logs_tail",
        "tools": SIX_TOOLS,
        "gold_diagnosis": {
            "status": "service_unresponsive",
            "action_code": "inspect_service",
            "evidence_ids": ["E001", "E002"],
        },
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Check health first; if unresponsive inspect logs."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "get_service_health", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "name": "get_service_health", "content": "{}"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {"name": "get_service_logs_tail", "arguments": '{"lines": 20}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c2", "name": "get_service_logs_tail", "content": "{}"},
            {
                "role": "assistant",
                "content": '{"status":"service_unresponsive","action_code":"inspect_service","evidence_ids":["E001","E002"],"summary":"Health timed out and logs show connection refused."}',
            },
        ],
    }
    obs1 = {"evidence_id": "E001", "tool": "get_service_health", "ok": True, "data": {"state": "unavailable"}}
    obs2 = {"evidence_id": "E002", "tool": "get_service_logs_tail", "ok": True, "data": {"error_count": 3}}
    skip_json = '{"status":"service_unresponsive","action_code":"inspect_service","evidence_ids":["E001"],"summary":"Health timed out."}'
    full_json = '{"status":"service_unresponsive","action_code":"inspect_service","evidence_ids":["E001","E002"],"summary":"Health timed out and logs show connection refused."}'

    # Skipping Turn-2 drilldown MUST fail required_tools_ok, dag_branch_ok, e2e_exact_ok, e2e_strict_ok
    sc_skip = eval_sft._score_rollout(
        drill_row,
        [("get_service_health", {})],
        [obs1],
        skip_json,
        turn_tool_batches=[[("get_service_health", {})]],
    )
    assert sc_skip["t1_exact_call_ok"] is True
    assert sc_skip["required_tools_ok"] is False
    assert sc_skip["dag_branch_ok"] is False
    assert sc_skip["e2e_exact_ok"] is False
    assert sc_skip["e2e_strict_ok"] is False

    # Completing Turn-2 drilldown MUST pass all checks
    sc_full = eval_sft._score_rollout(
        drill_row,
        [("get_service_health", {})],
        [obs1, obs2],
        full_json,
        turn_tool_batches=[[("get_service_health", {})], [("get_service_logs_tail", {"lines": 20})]],
    )
    assert sc_full["required_tools_ok"] is True
    assert sc_full["dag_branch_ok"] is True
    assert sc_full["e2e_exact_ok"] is True
    assert sc_full["e2e_strict_ok"] is True

    # Over-calling on dag_early_stop MUST fail dag_branch_ok and e2e_strict_ok
    early_row = {
        "query_type": "hard",
        "tool_needed": True,
        "scenario_hint": "dag_early_stop:get_service_health",
        "tools": SIX_TOOLS,
        "gold_diagnosis": {"status": "healthy", "action_code": "none", "evidence_ids": ["E001"]},
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Check health first; if healthy stop, otherwise inspect logs."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "get_service_health", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "name": "get_service_health", "content": "{}"},
            {
                "role": "assistant",
                "content": '{"status":"healthy","action_code":"none","evidence_ids":["E001"],"summary":"Health endpoint returned HTTP 200."}',
            },
        ],
    }
    sc_over = eval_sft._score_rollout(
        early_row,
        [("get_service_health", {})],
        [obs1, obs2],
        '{"status":"healthy","action_code":"none","evidence_ids":["E001","E002"],"summary":"Service healthy."}',
        turn_tool_batches=[[("get_service_health", {})], [("get_service_logs_tail", {"lines": 20})]],
    )
    assert sc_over["dag_branch_ok"] is False
    assert sc_over["e2e_exact_ok"] is False
    assert sc_over["e2e_strict_ok"] is False


def test_data_prep_6_tool_ground_truth_dag_edges_and_hallucination_gates() -> None:
    if str(REPO_FT_DIR) not in sys.path:
        sys.path.insert(0, str(REPO_FT_DIR))
    from utils import data_prep

    assert set(data_prep.N12_TELEMETRY_TOOLS) == eval_sft.EXPECTED_TOOL_NAMES
    assert len(data_prep.N12_TELEMETRY_TOOLS) == 6
    assert all(u in eval_sft.EXPECTED_TOOL_NAMES and v in eval_sft.EXPECTED_TOOL_NAMES for u, v in data_prep.N12_DAG_DRILLDOWN_EDGES)

    # All 7 statuses via derive_ground_truth
    assert data_prep.derive_ground_truth([], tool_needed=False) == ("info", "none", [])
    assert data_prep.derive_ground_truth(
        [{"evidence_id": "E001", "tool": "get_service_health", "ok": False, "data": {}}], True
    ) == ("unresolved", "collect_more_data", [])
    assert data_prep.derive_ground_truth(
        [{"evidence_id": "E001", "tool": "get_service_health", "ok": True, "data": {"state": "unavailable", "http_status": None}}], True
    ) == ("service_unresponsive", "inspect_service", ["E001"])
    assert data_prep.derive_ground_truth(
        [{"evidence_id": "E001", "tool": "get_service_logs_tail", "ok": True, "data": {"lines": ["ERROR upstream connection refused"], "error_count": 1}}], True
    ) == ("service_unresponsive", "inspect_service", ["E001"])
    assert data_prep.derive_ground_truth(
        [{"evidence_id": "E001", "tool": "get_jetson_status", "ok": True, "data": {"temperatures_c": {"gpu-thermal": 84.0}, "load_1m": 2.0}}], True
    ) == ("thermal_warning", "inspect_hardware", ["E001"])
    assert data_prep.derive_ground_truth(
        [{"evidence_id": "E001", "tool": "get_process_memory_history", "ok": True, "data": {"rss_kib": [10000, 11000, 12000, 13000, 14000]}}], True
    ) == ("memory_growth", "inspect_memory", ["E001"])
    assert data_prep.derive_ground_truth(
        [{"evidence_id": "E001", "tool": "get_gpu_and_power", "ok": True, "data": {"gpu_load_percent": 90.0}}], True
    ) == ("high_load", "inspect_hardware", ["E001"])
    assert data_prep.derive_ground_truth(
        [{"evidence_id": "E001", "tool": "get_top_processes", "ok": True, "data": {"processes": [{"pid": 42, "comm": "n12-service", "cpu_percent": 88.0}]}}], True
    ) == ("high_load", "inspect_hardware", ["E001"])
    assert data_prep.derive_ground_truth(
        [{"evidence_id": "E001", "tool": "get_jetson_status", "ok": True, "data": {"temperatures_c": {"cpu-thermal": 55.0}, "load_1m": 4.5}}], True
    ) == ("high_load", "inspect_hardware", ["E001"])
    assert data_prep.derive_ground_truth(
        [{"evidence_id": "E001", "tool": "get_service_health", "ok": True, "data": {"state": "responding", "http_status": 200}}], True
    ) == ("healthy", "none", ["E001"])

    # PID & named-process hallucination regression gates
    obs = [{"evidence_id": "E001", "tool": "get_jetson_status", "ok": True, "data": {"load_1m": 1.0}}]
    assert data_prep.find_hallucinated_pids("PID 9999 spiked.", obs) == ["9999"]
    assert data_prep.find_hallucinated_process_names("nginx worker crashed.", obs) == ["nginx"]
