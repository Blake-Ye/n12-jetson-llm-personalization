"""Closed-loop multi-turn evaluator for Base vs Prompt vs LoRA on pure-6-tool core N12 test.jsonl."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import ablation
import paper_prompts as paper
from plan import DEFAULTS, summary_matches, compare, expected_batches, evidence_matches
from data_prep import derive_ground_truth
from energy_monitor import (
    GpuEnergyMonitor,
    compute_net_dynamic_energy_j,
    query_gpu_info,
    select_best_gpu,
)

EXPECTED_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "get_service_health",
        "get_process_memory_history",
        "get_gpu_and_power",
        "get_jetson_status",
        "get_top_processes",
        "get_service_logs_tail",
    }
)
_N12_TOOL_NAMES: frozenset[str] = EXPECTED_TOOL_NAMES

FORBIDDEN_LEGACY_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "final_result",
        "collect_service_diagnostics",
    }
)

CHECK_NAMES: tuple[str, ...] = (
    "service_health",
    "process_memory",
    "gpu_and_power",
    "jetson_status",
    "top_processes",
    "service_logs",
)

_TOOL_TO_CHECK: dict[str, str] = {
    "get_service_health": "service_health",
    "get_process_memory_history": "process_memory",
    "get_gpu_and_power": "gpu_and_power",
    "get_jetson_status": "jetson_status",
    "get_top_processes": "top_processes",
    "get_service_logs_tail": "service_logs",
}

VALID_STATUSES: frozenset[str] = frozenset(
    {
        "healthy",
        "memory_growth",
        "service_unresponsive",
        "high_load",
        "thermal_warning",
        "info",
        "unresolved",
    }
)

VALID_ACTION_CODES: frozenset[str] = frozenset(
    {
        "none",
        "inspect_service",
        "inspect_memory",
        "inspect_hardware",
        "collect_more_data",
    }
)

SCENARIOS: tuple[str, ...] = (
    "healthy",
    "memory_growth",
    "service_unresponsive",
    "high_load",
    "thermal_warning",
    "info",
)

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_FENCED_JSON_RE = re.compile(
    r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE
)
_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)
_ERROR_LINE_RE = re.compile(
    r"\b(error|err|exception|traceback|critical|fatal|fail(?:ed)?|timeout|refused)\b",
    re.IGNORECASE,
)
_WARN_LINE_RE = re.compile(
    r"\b(warn|warning|slow|retry|throttl(?:e|ed|ing))\b", re.IGNORECASE
)

_SCENARIO_LOGS: dict[str, list[str]] = {
    "healthy": [
        "2026-12-05T10:00:01Z INFO service started on port 8000",
        "2026-12-05T10:00:05Z INFO GET /health 200 3.8ms",
        "2026-12-05T10:00:10Z INFO inference batch completed in 18.2ms",
        "2026-12-05T10:00:15Z INFO GET /health 200 4.2ms",
    ],
    "info": [
        "2026-12-05T10:00:01Z INFO service started on port 8000",
        "2026-12-05T10:00:05Z INFO GET /health 200 4.0ms",
    ],
    "memory_growth": [
        "2026-12-05T10:00:01Z INFO inference cache size=4096",
        "2026-12-05T10:00:08Z WARN retained buffer pool growing steadily",
        "2026-12-05T10:00:15Z INFO GET /health 200 6.8ms",
    ],
    "service_unresponsive": [
        "2026-12-05T10:00:01Z INFO worker pool initialized",
        "2026-12-05T10:00:06Z WARN worker queue saturated (depth=64)",
        "2026-12-05T10:00:10Z ERROR health handler timeout after 1000ms",
        "2026-12-05T10:00:14Z ERROR upstream socket connection refused",
    ],
    "high_load": [
        "2026-12-05T10:00:02Z INFO concurrent inference requests=8",
        "2026-12-05T10:00:07Z WARN high CPU/GPU queue latency=48.5ms",
        "2026-12-05T10:00:12Z INFO GET /health 200 48.5ms",
    ],
    "thermal_warning": [
        "2026-12-05T10:00:03Z INFO sustained inference workload active",
        "2026-12-05T10:00:08Z WARN gpu-thermal exceeded 80C threshold (85.2C)",
        "2026-12-05T10:00:12Z WARN thermal throttling engaged on Jetson SoC",
    ],
}


class ReplayToolUnavailable(Exception):
    """Raised when a simulated telemetry probe is unavailable in the replay snapshot."""


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def _count_log_severity(lines: list[str]) -> tuple[int, int]:
    error_count = 0
    warn_count = 0
    for line in lines:
        if _ERROR_LINE_RE.search(line):
            error_count += 1
        elif _WARN_LINE_RE.search(line):
            warn_count += 1
    return error_count, warn_count


def _validate_int_range(name: str, value: Any, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"Parameter '{name}' must be an integer, got {type(value).__name__}"
        )
    if value < low or value > high:
        raise ValueError(
            f"Parameter '{name}' must be between {low} and {high}, got {value}"
        )
    return value


def _validate_sort_key(name: str, by: Any) -> str:
    if by not in ("cpu", "rss"):
        raise ValueError(f"Parameter '{name}' must be 'cpu' or 'rss', got {by!r}")
    return str(by)


class ReplayExecutor:
    """Self-contained deterministic executor for all 6 core read-only N12 tools over a telemetry snapshot.

    Supported ``telemetry_snapshot`` schema (all keys optional; falls back to scenario baseline):
    - ``scenario`` (str): one of ``healthy``, ``memory_growth``, ``service_unresponsive``,
      ``high_load``, ``thermal_warning``, ``info`` (default: constructor ``scenario`` or ``"healthy"``).
    - ``unavailable_tools`` (list[str] | dict[str, str]): tool names (e.g. ``"get_service_health"``)
      or short check names (e.g. ``"service_health"``) that must fail with ``ok=False``.
    - Per-probe data dicts keyed by full tool name (``get_service_health``,
      ``get_process_memory_history``, ``get_gpu_and_power``, ``get_jetson_status``,
      ``get_top_processes``, ``get_service_logs_tail``), short check name (``service_health``,
      ``process_memory``, ``gpu_and_power``, ``jetson_status``, ``top_processes``,
      ``service_logs``), or nested under ``checks: {<check_name>: ...}``.
      Each per-probe dict may also be an explicit status envelope ``{"ok": False, "error": "..."}``
      or ``{"ok": True, "data": {...}}``.
    """

    source: str = "synthetic_replay"

    def __init__(
        self,
        telemetry_snapshot: dict[str, Any] | None = None,
        *,
        scenario: str = "healthy",
    ) -> None:
        self.snapshot: dict[str, Any] = (
            copy.deepcopy(telemetry_snapshot)
            if isinstance(telemetry_snapshot, dict)
            else {}
        )
        snap_scenario = self.snapshot.get("scenario")
        chosen = (
            snap_scenario
            if isinstance(snap_scenario, str) and snap_scenario in SCENARIOS
            else scenario
        )
        self.scenario: str = chosen if chosen in SCENARIOS else "healthy"
        self.observations: list[dict[str, Any]] = []
        self._counter: int = 0

    @property
    def ok_evidence_ids(self) -> set[str]:
        return {
            obs["evidence_id"] for obs in self.observations if obs.get("ok") is True
        }

    def _next_evidence_id(self) -> str:
        self._counter += 1
        return f"E{self._counter:03d}"

    def _check_unavailable_list(self, method_name: str, check_name: str) -> None:
        unavail = self.snapshot.get("unavailable_tools")
        if isinstance(unavail, dict):
            if method_name in unavail:
                raise ReplayToolUnavailable(
                    str(unavail[method_name] or f"{check_name} is unavailable")
                )
            if check_name in unavail:
                raise ReplayToolUnavailable(
                    str(unavail[check_name] or f"{check_name} is unavailable")
                )
        elif isinstance(unavail, (list, tuple, set)):
            if method_name in unavail or check_name in unavail:
                raise ReplayToolUnavailable(f"{check_name} probe is unavailable")

    def _raw_override(self, method_name: str, check_name: str) -> dict[str, Any] | None:
        if not self.snapshot:
            return None
        override: Any = None
        if method_name in self.snapshot:
            override = self.snapshot[method_name]
        elif check_name in self.snapshot:
            override = self.snapshot[check_name]
        elif (
            isinstance(self.snapshot.get("checks"), dict)
            and check_name in self.snapshot["checks"]
        ):
            override = self.snapshot["checks"][check_name]
        if not isinstance(override, dict):
            return None
        if override.get("ok") is True and isinstance(override.get("data"), dict):
            return override["data"]
        return override

    def _resolve_snapshot(
        self,
        method_name: str,
        check_name: str,
        baseline: dict[str, Any],
    ) -> dict[str, Any]:
        self._check_unavailable_list(method_name, check_name)
        if not self.snapshot:
            return copy.deepcopy(baseline)

        override: Any = None
        if method_name in self.snapshot:
            override = self.snapshot[method_name]
        elif check_name in self.snapshot:
            override = self.snapshot[check_name]
        elif (
            isinstance(self.snapshot.get("checks"), dict)
            and check_name in self.snapshot["checks"]
        ):
            override = self.snapshot["checks"][check_name]

        if override is None:
            return copy.deepcopy(baseline)
        if not isinstance(override, dict):
            raise ValueError(f"Snapshot override for {method_name} must be a dict")

        override_copy = copy.deepcopy(override)
        if override_copy.get("ok") is False:
            raise ReplayToolUnavailable(
                str(override_copy.get("error") or f"{check_name} is unavailable")
            )
        if override_copy.get("ok") is True and isinstance(
            override_copy.get("data"), dict
        ):
            override_copy = override_copy["data"]

        merged = _deep_merge(baseline, override_copy)
        if (
            method_name == "get_service_health"
            and override_copy.get("state") == "responding"
        ):
            if "reason" not in override_copy:
                merged.pop("reason", None)
        return copy.deepcopy(merged)

    def _get_service_health(self) -> dict[str, Any]:
        if self.scenario == "service_unresponsive":
            baseline: dict[str, Any] = {
                "state": "unavailable",
                "http_status": None,
                "reason": "timeout",
            }
        elif self.scenario == "high_load":
            baseline = {"state": "responding", "http_status": 200, "latency_ms": 48.5}
        elif self.scenario == "thermal_warning":
            baseline = {"state": "responding", "http_status": 200, "latency_ms": 24.0}
        else:
            baseline = {"state": "responding", "http_status": 200, "latency_ms": 4.2}
        return self._resolve_snapshot("get_service_health", "service_health", baseline)

    def _get_process_memory_history(self, samples: int = 5) -> dict[str, Any]:
        n = _validate_int_range("samples", samples, 3, 10)
        offsets = [round(i * 0.5, 1) for i in range(n)]
        if self.scenario == "memory_growth":
            values = [12_000 + i * 7_000 for i in range(n)]
        elif self.scenario == "high_load":
            values = [182_000 + (i % 2) * 80 for i in range(n)]
        else:
            values = [12_000 + (i % 2) * 40 for i in range(n)]
        baseline = {
            "offsets_s": offsets,
            "rss_kib": values,
            "delta_kib": values[-1] - values[0],
        }
        resolved = self._resolve_snapshot(
            "get_process_memory_history", "process_memory", baseline
        )
        rss = list(resolved["rss_kib"][:n])
        resolved_offsets = list(
            resolved.get("offsets_s", [round(i * 0.5, 1) for i in range(len(rss))])[
                : len(rss)
            ]
        )
        delta = rss[-1] - rss[0] if rss else 0
        return {
            **resolved,
            "offsets_s": resolved_offsets,
            "rss_kib": rss,
            "delta_kib": delta,
        }

    def _get_gpu_and_power(self) -> dict[str, Any]:
        profiles: dict[str, dict[str, Any]] = {
            "healthy": {
                "gpu_load_percent": 16.0,
                "gpu_freq_mhz": 306.0,
                "power_mw": {"VDD_IN": 7450, "VDD_CPU_GPU_CV": 1850, "VDD_SOC": 1420},
                "total_power_mw": 7450,
                "power_mode": "25W",
            },
            "info": {
                "gpu_load_percent": 15.8,
                "gpu_freq_mhz": 306.0,
                "power_mw": {"VDD_IN": 7380, "VDD_CPU_GPU_CV": 1810, "VDD_SOC": 1410},
                "total_power_mw": 7380,
                "power_mode": "25W",
            },
            "memory_growth": {
                "gpu_load_percent": 20.5,
                "gpu_freq_mhz": 408.0,
                "power_mw": {"VDD_IN": 8200, "VDD_CPU_GPU_CV": 2150, "VDD_SOC": 1490},
                "total_power_mw": 8200,
                "power_mode": "25W",
            },
            "service_unresponsive": {
                "gpu_load_percent": 4.5,
                "gpu_freq_mhz": 306.0,
                "power_mw": {"VDD_IN": 5600, "VDD_CPU_GPU_CV": 920, "VDD_SOC": 1350},
                "total_power_mw": 5600,
                "power_mode": "25W",
            },
            "high_load": {
                "gpu_load_percent": 92.5,
                "gpu_freq_mhz": 1020.0,
                "power_mw": {"VDD_IN": 18500, "VDD_CPU_GPU_CV": 11200, "VDD_SOC": 2100},
                "total_power_mw": 18500,
                "power_mode": "25W",
            },
            "thermal_warning": {
                "gpu_load_percent": 68.0,
                "gpu_freq_mhz": 816.0,
                "power_mw": {"VDD_IN": 19800, "VDD_CPU_GPU_CV": 12100, "VDD_SOC": 2250},
                "total_power_mw": 19800,
                "power_mode": "25W",
            },
        }
        return self._resolve_snapshot(
            "get_gpu_and_power", "gpu_and_power", profiles[self.scenario]
        )

    def _get_jetson_status(self) -> dict[str, Any]:
        if self.scenario == "thermal_warning":
            baseline: dict[str, Any] = {
                "load_1m": 3.2,
                "mem_available_kib": 3_950_000,
                "disk_used_percent": 43.0,
                "temperatures_c": {
                    "cpu-thermal": 83.5,
                    "gpu-thermal": 85.2,
                    "soc0-thermal": 81.8,
                },
                "fan_rpm": 5200,
                "nvme_temp_c": 46.5,
            }
        elif self.scenario == "high_load":
            baseline = {
                "load_1m": 5.4,
                "mem_available_kib": 3_600_000,
                "disk_used_percent": 43.0,
                "temperatures_c": {
                    "cpu-thermal": 68.5,
                    "gpu-thermal": 67.0,
                    "soc0-thermal": 65.5,
                },
                "fan_rpm": 3600,
                "nvme_temp_c": 42.0,
            }
        elif self.scenario == "memory_growth":
            baseline = {
                "load_1m": 1.3,
                "mem_available_kib": 3_200_000,
                "disk_used_percent": 42.5,
                "temperatures_c": {
                    "cpu-thermal": 51.0,
                    "gpu-thermal": 49.5,
                    "soc0-thermal": 48.0,
                },
                "fan_rpm": 2300,
                "nvme_temp_c": 39.0,
            }
        else:
            baseline = {
                "load_1m": 0.8,
                "mem_available_kib": 4_600_000,
                "disk_used_percent": 42.5,
                "temperatures_c": {
                    "cpu-thermal": 47.5,
                    "gpu-thermal": 45.0,
                    "soc0-thermal": 44.5,
                },
                "fan_rpm": 2100,
                "nvme_temp_c": 38.0,
            }
        return self._resolve_snapshot("get_jetson_status", "jetson_status", baseline)

    def _get_top_processes(self, by: str = "cpu", limit: int = 5) -> dict[str, Any]:
        sort_by = _validate_sort_key("by", by)
        n = _validate_int_range("limit", limit, 1, 10)
        app_cpu = (
            92.4
            if self.scenario == "high_load"
            else (55.0 if self.scenario == "thermal_warning" else 6.5)
        )
        app_rss = (
            340_000
            if self.scenario == "memory_growth"
            else (182_000 if self.scenario == "high_load" else 12_040)
        )
        processes = [
            {
                "pid": 1420,
                "comm": "llama-server",
                "cpu_percent": 18.5,
                "rss_kib": 1_450_000,
            },
            {
                "pid": 1588,
                "comm": "n12-service",
                "cpu_percent": app_cpu,
                "rss_kib": app_rss,
            },
            {
                "pid": 412,
                "comm": "systemd-journald",
                "cpu_percent": 1.1,
                "rss_kib": 48_000,
            },
            {
                "pid": 825,
                "comm": "nvargus-daemon",
                "cpu_percent": 0.8,
                "rss_kib": 36_400,
            },
            {"pid": 1024, "comm": "python3", "cpu_percent": 2.4, "rss_kib": 64_200},
        ]
        baseline = {"by": sort_by, "limit": n, "processes": processes}
        resolved = self._resolve_snapshot(
            "get_top_processes", "top_processes", baseline
        )
        sort_field = "cpu_percent" if sort_by == "cpu" else "rss_kib"
        sorted_procs = sorted(
            resolved["processes"], key=lambda p: p[sort_field], reverse=True
        )[:n]
        return {**resolved, "by": sort_by, "limit": n, "processes": sorted_procs}

    def _get_service_logs_tail(self, lines: int = 20) -> dict[str, Any]:
        n = _validate_int_range("lines", lines, 10, 50)
        raw_lines = _SCENARIO_LOGS[self.scenario]
        err_c, warn_c = _count_log_severity(raw_lines)
        baseline = {
            "lines": raw_lines,
            "line_count": len(raw_lines),
            "error_count": err_c,
            "warn_count": warn_c,
        }
        resolved = self._resolve_snapshot(
            "get_service_logs_tail", "service_logs", baseline
        )
        tail = list(resolved["lines"][-n:])
        t_err, t_warn = _count_log_severity(tail)
        return {
            **resolved,
            "lines": tail,
            "line_count": len(tail),
            "error_count": t_err,
            "warn_count": t_warn,
        }

    def execute(
        self, tool_name: str, arguments: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Execute one of the 6 core read-only tools and record a sequential ``ToolObservation`` dict."""
        args = dict(arguments) if isinstance(arguments, dict) else {}
        evidence_id = self._next_evidence_id()
        ok = True
        data: dict[str, Any] = {}
        error_msg: str | None = None
        recorded_args: dict[str, Any] = dict(args)

        try:
            if tool_name == "get_service_health":
                recorded_args = {}
                data = self._get_service_health()
            elif tool_name == "get_process_memory_history":
                samples = args.get("samples", 5)
                recorded_args = {"samples": samples}
                data = self._get_process_memory_history(samples=samples)
            elif tool_name == "get_gpu_and_power":
                recorded_args = {}
                data = self._get_gpu_and_power()
            elif tool_name == "get_jetson_status":
                recorded_args = {}
                data = self._get_jetson_status()
            elif tool_name == "get_top_processes":
                by = args.get("by", "cpu")
                limit = args.get("limit", 5)
                recorded_args = {"by": by, "limit": limit}
                data = self._get_top_processes(by=by, limit=limit)
            elif tool_name == "get_service_logs_tail":
                lines = args.get("lines", 20)
                recorded_args = {"lines": lines}
                data = self._get_service_logs_tail(lines=lines)
            else:
                ok = False
                error_msg = f"Unknown tool: {tool_name}"
        except (ReplayToolUnavailable, OSError, ValueError, TypeError) as exc:
            ok = False
            data = {}
            error_msg = (
                str(exc)
                if isinstance(exc, ReplayToolUnavailable)
                else f"{type(exc).__name__}: {exc}"
            )

        obs: dict[str, Any] = {
            "evidence_id": evidence_id,
            "tool": tool_name,
            "arguments": recorded_args,
            "ok": ok,
            "source": self.source,
            "data": data,
        }
        if error_msg is not None:
            obs["error"] = error_msg
        self.observations.append(obs)
        return obs


def _validate_row_tools(row: dict[str, Any], idx: int) -> None:
    tools = row.get("tools")
    if not isinstance(tools, list):
        raise ValueError(f"test row {idx}: 'tools' must be a list of 6 schemas")
    names = [
        t["function"]["name"]
        for t in tools
        if isinstance(t, dict)
        and isinstance(t.get("function"), dict)
        and isinstance(t["function"].get("name"), str)
    ]
    for forbidden in sorted(FORBIDDEN_LEGACY_TOOL_NAMES):
        if forbidden in names:
            raise ValueError(
                f"test row {idx}: legacy '{forbidden}' tool is forbidden in pure-6-tool protocol"
            )
    if len(names) != 6 or len(set(names)) != 6 or set(names) != EXPECTED_TOOL_NAMES:
        raise ValueError(f"test row {idx}: expected strictly 6 N12 tools, got {names}")
    for msg_idx, msg in enumerate(row.get("messages") or []):
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") if isinstance(tc, dict) else None
            fn_name = fn.get("name") if isinstance(fn, dict) else None
            if fn_name in FORBIDDEN_LEGACY_TOOL_NAMES:
                raise ValueError(
                    f"test row {idx} msg {msg_idx}: legacy '{fn_name}' tool_call is forbidden in V3 protocol"
                )
            if isinstance(fn_name, str) and fn_name not in EXPECTED_TOOL_NAMES:
                raise ValueError(
                    f"test row {idx} msg {msg_idx}: unknown tool_call '{fn_name}'"
                )


def _norm_call(name: str, args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    eff = {**copy.deepcopy(DEFAULTS.get(name, {})), **copy.deepcopy(args)}
    return name, eff


def _call_sort_key(call: tuple[str, dict[str, Any]]) -> tuple[str, str]:
    name, args = call
    return (name, json.dumps(args, sort_keys=True, ensure_ascii=False))


def _sort_norm_calls(
    calls: list[tuple[str, dict[str, Any]]],
) -> list[tuple[str, dict[str, Any]]]:
    return sorted((_norm_call(name, args) for name, args in calls), key=_call_sort_key)


def _parse_qwen3_tool_calls(text: str) -> list[tuple[str, dict[str, Any]]]:
    calls: list[tuple[str, dict[str, Any]]] = []
    for raw in _TOOL_CALL_RE.findall(text):
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            return []
        if not isinstance(obj, dict):
            return []
        name = obj.get("name")
        args = obj.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                return []
        if not isinstance(name, str) or not isinstance(args, dict):
            return []
        calls.append((name, args))
    return calls


def _strip_special_tokens(text: str) -> str:
    clean = text
    for tok in ("<|im_end|>", "<|endoftext|>", "<|im_start|>"):
        clean = clean.replace(tok, "")
    return clean.strip()


def _is_valid_diagnosis_schema(obj: Any) -> bool:
    if not isinstance(obj, dict):
        return False
    if set(obj) != {"status", "action_code", "evidence_ids", "summary"}:
        return False
    if not isinstance(obj["status"], str) or not isinstance(obj["action_code"], str):
        return False
    if obj.get("status") not in VALID_STATUSES:
        return False
    if obj.get("action_code") not in VALID_ACTION_CODES:
        return False
    ev = obj.get("evidence_ids")
    if not isinstance(ev, list) or not all(isinstance(x, str) for x in ev):
        return False
    summary = obj.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        return False
    return True


def _parse_diagnosis_json(raw_text: str) -> tuple[dict[str, Any] | None, bool, bool]:
    """Parse final assistant text into ``(diag_dict, strict_json_ok, parsed_json_ok)``.

    - ``strict_json_ok`` is True only when the stripped output (without special tokens) is
      strictly a single raw JSON object matching the ``DiagnosisOutput`` schema.
    - ``parsed_json_ok`` is True when either strict raw JSON OR a fenced/embedded JSON object
      fallback parses cleanly into a valid ``DiagnosisOutput`` schema.
    """
    if "<tool_call>" in raw_text or "</tool_call>" in raw_text:
        return None, False, False

    clean = _strip_special_tokens(raw_text)
    if not clean:
        return None, False, False

    try:
        strict_obj = json.loads(clean)
    except json.JSONDecodeError:
        strict_obj = None

    if isinstance(strict_obj, dict):
        valid = _is_valid_diagnosis_schema(strict_obj)
        return strict_obj, valid, valid

    # Fallback 1: fenced ```json ... ``` block
    for m in _FENCED_JSON_RE.finditer(clean):
        try:
            obj = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj, False, _is_valid_diagnosis_schema(obj)

    # Fallback 2: embedded {...} JSON object
    m_obj = _JSON_OBJ_RE.search(clean)
    if m_obj:
        try:
            obj = json.loads(m_obj.group(0))
        except json.JSONDecodeError:
            return None, False, False
        if isinstance(obj, dict):
            return obj, False, _is_valid_diagnosis_schema(obj)

    return None, False, False


def _extract_expected_first_calls(
    row: dict[str, Any],
) -> list[tuple[str, dict[str, Any]]]:
    if not row.get("tool_needed"):
        return []
    return _sort_norm_calls(expected_batches(row)[0])


def _extract_gold_diagnosis(row: dict[str, Any]) -> dict[str, Any]:
    gold = row.get("gold_diagnosis")
    if isinstance(gold, dict) and "status" in gold and "action_code" in gold:
        return {
            "status": gold["status"],
            "action_code": gold["action_code"],
            "evidence_ids": list(gold.get("evidence_ids", [])),
        }
    final_msg = row["messages"][-1]
    content = final_msg.get("content", "")
    parsed = json.loads(content)
    return {
        "status": parsed["status"],
        "action_code": parsed["action_code"],
        "evidence_ids": list(parsed.get("evidence_ids", [])),
    }


def _extract_expected_all_tools(row: dict[str, Any]) -> set[str]:
    """Return the set of all distinct expected tool names across all assistant turns in ``row``."""
    return {name for batch in expected_batches(row) for name, _ in batch}


def _parse_dag_hint(hint: Any) -> tuple[str | None, str | None, str | None]:
    """Parse ``dag_drilldown:u->v`` or ``dag_early_stop:u`` into ``(kind, u, v)``."""
    if not isinstance(hint, str):
        return None, None, None
    s = hint.strip()
    if s.startswith("dag_drilldown:"):
        body = s.split(":", 1)[1]
        if "->" in body:
            u, v = (part.strip() for part in body.split("->", 1))
            if u and v:
                return "dag_drilldown", u, v
    elif s.startswith("dag_early_stop:"):
        u = s.split(":", 1)[1].strip()
        if u:
            return "dag_early_stop", u, None
    return None, None, None


def _score_rollout(
    row: dict[str, Any],
    turn1_calls: list[tuple[str, dict[str, Any]]],
    observations: list[dict[str, Any]],
    final_raw_text: str,
    *,
    budget_exhausted: bool = False,
    turn_tool_batches: list[list[tuple[str, dict[str, Any]]]] | None = None,
) -> dict[str, Any]:
    """Score a closed-loop multi-turn rollout fairly across no_tool, parallel, and DAG queries."""
    tool_needed = bool(row["tool_needed"])
    exp_calls = _extract_expected_first_calls(row)
    exp_all_tools = _extract_expected_all_tools(row)
    dag_kind, dag_u, dag_v = _parse_dag_hint(row.get("scenario_hint"))
    gold_diag = _extract_gold_diagnosis(row)
    gold_status = gold_diag["status"]
    gold_action = gold_diag["action_code"]

    num_tool_calls = len(observations)
    called_tools_ordered = [
        str(obs.get("tool") or "") for obs in observations if obs.get("tool")
    ]
    called_tools_set = set(called_tools_ordered)
    valid_ok_ids = {obs["evidence_id"] for obs in observations if obs.get("ok") is True}

    if budget_exhausted:
        diag, strict_json_ok, parsed_json_ok = None, False, False
    else:
        diag, strict_json_ok, parsed_json_ok = _parse_diagnosis_json(final_raw_text)

    if turn_tool_batches is None:
        turn_tool_batches = [turn1_calls] if turn1_calls else []
        for obs in observations[len(turn1_calls) :]:
            turn_tool_batches.append([(obs["tool"], obs.get("arguments", {}))])
    plan = compare(row, turn_tool_batches)
    plan["plan_ok"] &= (
        not budget_exhausted and sum(map(len, turn_tool_batches)) == num_tool_calls
    )
    dag_branch_ok = plan["plan_ok"] if dag_kind else None
    t1_timing_ok = (
        bool(turn1_calls) and all(n in EXPECTED_TOOL_NAMES for n, _ in turn1_calls)
        if tool_needed
        else not turn1_calls and not observations
    )
    t1_tool_ok = t1_timing_ok and sorted(n for n, _ in turn1_calls) == sorted(
        n for n, _ in exp_calls
    )
    t1_exact_call_ok = t1_tool_ok and list(
        map(_call_sort_key, _sort_norm_calls(turn1_calls))
    ) == list(map(_call_sort_key, exp_calls))
    required_tools_ok = (
        exp_all_tools <= called_tools_set if tool_needed else not observations
    )
    status_ok = isinstance(diag, dict) and diag.get("status") == gold_status
    action_ok = isinstance(diag, dict) and diag.get("action_code") == gold_action
    evidence_ok = evidence_matches(diag, observations) and (
        not tool_needed or bool(observations)
    )
    summary = (diag or {}).get("summary")
    summary_ok = summary_matches(row, summary, observations)
    e2e_exact_ok = (
        plan["plan_ok"]
        and parsed_json_ok
        and status_ok
        and action_ok
        and evidence_ok
        and summary_ok
    )
    e2e_strict_ok = e2e_exact_ok and strict_json_ok

    # Counterfactual diagnostic only. Never feed expected tools or labels into the rule.
    rule_status, rule_action, _ = derive_ground_truth(observations, bool(observations))
    return {
        "rule_diagnosis_ok": (rule_status, rule_action) == (gold_status, gold_action),
        **plan,
        "expected_calls": [[n, a] for n, a in exp_calls],
        "expected_tools": [n for n, _ in exp_calls],
        "expected_all_tools": sorted(exp_all_tools),
        "dag_kind": dag_kind,
        "gold_status": gold_status,
        "gold_action_code": gold_action,
        "valid_ok_evidence_ids": sorted(valid_ok_ids),
        "pred_status": diag.get("status") if isinstance(diag, dict) else None,
        "pred_action_code": diag.get("action_code") if isinstance(diag, dict) else None,
        "pred_evidence_ids": diag.get("evidence_ids")
        if isinstance(diag, dict)
        else None,
        "strict_json_ok": strict_json_ok,
        "parsed_json_ok": parsed_json_ok,
        "t1_timing_ok": t1_timing_ok,
        "t1_tool_ok": t1_tool_ok,
        "t1_exact_call_ok": t1_exact_call_ok,
        "required_tools_ok": required_tools_ok,
        "dag_branch_ok": dag_branch_ok,
        "status_ok": status_ok,
        "action_ok": action_ok,
        "evidence_ok": evidence_ok,
        "summary_ok": summary_ok,
        "e2e_exact_ok": e2e_exact_ok,
        "e2e_strict_ok": e2e_strict_ok,
        "budget_exhausted": budget_exhausted,
    }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"count": 0}
    tp = fp = fn = 0
    for r in rows:
        pred = {o.get("tool") for o in (r.get("observations") or []) if o.get("tool")}
        gold = set(r.get("expected_all_tools") or [])
        tp += len(pred & gold)
        fp += len(pred - gold)
        fn += len(gold - pred)
    prec = tp / (tp + fp) if (tp + fp) else 1.0
    rec = tp / (tp + fn) if (tp + fn) else 1.0
    tool_f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0

    labels = sorted({r["gold_status"] for r in rows if r.get("gold_status")})
    f1s = []
    for lb in labels:
        ltp = sum(
            1 for r in rows if r.get("gold_status") == lb and r.get("pred_status") == lb
        )
        lfp = sum(
            1 for r in rows if r.get("gold_status") != lb and r.get("pred_status") == lb
        )
        lfn = sum(
            1 for r in rows if r.get("gold_status") == lb and r.get("pred_status") != lb
        )
        f1s.append((2 * ltp) / (2 * ltp + lfp + lfn) if (2 * ltp + lfp + lfn) else 0.0)

    tool_rows = [r for r in rows if r.get("tool_needed")]
    no_tool_rows = [r for r in rows if not r.get("tool_needed")]
    out: dict[str, Any] = {
        "count": n,
        "format_accuracy": round(sum(r["strict_json_ok"] for r in rows) / n, 4),
        "tool_precision": round(prec, 4),
        "tool_recall": round(rec, 4),
        "tool_f1": round(tool_f1, 4),
        "diagnosis_accuracy": round(sum(r["status_ok"] for r in rows) / n, 4),
        "diagnosis_macro_f1": round(sum(f1s) / len(f1s), 4) if f1s else 0.0,
        "pass_rate": round(sum(r["e2e_exact_ok"] for r in rows) / n, 4),
        "avg_tool_calls": round(sum(r["num_tool_calls"] for r in rows) / n, 2),
        "avg_llm_turns": round(sum(r["num_llm_turns"] for r in rows) / n, 2),
        "avg_input_tokens": round(sum(r["total_input_tokens"] for r in rows) / n, 1),
        "avg_output_tokens": round(sum(r["total_output_tokens"] for r in rows) / n, 1),
        "avg_latency_ms": round(sum(r["total_latency_ms"] for r in rows) / n, 2),
    }
    for metric in (
        "tool_set_ok",
        "call_multiset_ok",
        "plan_ok",
        "batch_match",
        "e2e_strict_ok",
        "evidence_ok",
        "action_ok",
        "summary_ok",
    ):
        out[metric.removesuffix("_ok") + "_accuracy"] = round(
            sum(r[metric] for r in rows) / n, 4
        )
    if tool_rows:
        out["rule_diagnosis_agreement"] = round(
            sum(r["rule_diagnosis_ok"] for r in tool_rows) / len(tool_rows), 4
        )
        out["ast_accuracy"] = round(
            sum(r["t1_exact_call_ok"] for r in tool_rows) / len(tool_rows), 4
        )
    if no_tool_rows:
        out["irrelevance_accuracy"] = round(
            sum(r["t1_timing_ok"] for r in no_tool_rows) / len(no_tool_rows), 4
        )
    return out


def _generate_one_turn(
    model: Any,
    tokenizer: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    max_new_tokens: int,
    torch_mod: Any,
    method=None,
) -> tuple[str, int, int, float]:
    rendered = paper.render(tokenizer, messages, tools, method)
    inputs = tokenizer(rendered, return_tensors="pt").to(model.device)
    in_toks = int(inputs["input_ids"].shape[1])
    pad_token_id = (
        tokenizer.pad_token_id
        if getattr(tokenizer, "pad_token_id", None) is not None
        else tokenizer.eos_token_id
    )

    t0 = time.perf_counter()
    with torch_mod.no_grad():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_token_id,
        )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    gen_ids = out_ids[0][in_toks:]
    out_toks = int(gen_ids.shape[0])
    gen_text = tokenizer.decode(gen_ids, skip_special_tokens=False)
    return gen_text, in_toks, out_toks, latency_ms


def _initial_messages(row, system_prompt):
    messages = [{"role": "user", "content": row["messages"][1]["content"]}]
    if system_prompt:
        messages.insert(0, {"role": "system", "content": system_prompt})
    return messages


class DiagnosisMessages(list):
    """Final turn with no callable tools or planner history."""


def _case_steps(row, idx, system_prompt, *, max_tool_calls=6, max_retries=0, diagnosis=None, method=None):
    """One independent replay; yield only the messages required for its next turn."""
    messages = _initial_messages(row, system_prompt)
    executor = ReplayExecutor(
        row.get("telemetry_snapshot"),
        scenario=str(row.get("scenario") or "healthy"),
    )

    tool_calls_used = 0
    llm_turns = 0
    retries_used = 0
    total_in_toks = 0
    total_out_toks = 0
    total_latency_ms = 0.0
    turn1_calls: list[tuple[str, dict[str, Any]]] = []
    turn_tool_batches: list[list[tuple[str, dict[str, Any]]]] = []
    final_raw_text = ""
    malformed = False
    budget_exhausted = False
    turn_outputs: list[str] = []

    max_turns = max_tool_calls + 1 + max_retries
    while llm_turns < max_turns:
        gen_text, in_toks, out_toks, latency_ms = yield messages
        llm_turns += 1
        total_in_toks += in_toks
        total_out_toks += out_toks
        total_latency_ms += latency_ms
        turn_outputs.append(gen_text)

        if method in paper.ARRAY + paper.TEXT:
            try:
                parsed_calls, gen_text = paper.parse(method, _strip_special_tokens(gen_text))
            except ValueError:
                malformed = True
                final_raw_text = ""
                break
        else:
            parsed_calls = _parse_qwen3_tool_calls(gen_text)
        if llm_turns == 1:
            turn1_calls = parsed_calls

        if ("<tool_call>" in gen_text or "</tool_call>" in gen_text) and (
            not parsed_calls
            or len(parsed_calls) != gen_text.count("<tool_call>")
            or len(parsed_calls) != gen_text.count("</tool_call>")
        ):
            malformed = True
            final_raw_text = gen_text
            break
        if parsed_calls:
            if tool_calls_used >= max_tool_calls:
                budget_exhausted = True
                final_raw_text = gen_text
                break
            remaining = max_tool_calls - tool_calls_used
            if len(parsed_calls) > remaining:
                budget_exhausted = True
            calls_to_run = parsed_calls[:remaining]
            turn_tool_batches.append(list(calls_to_run))
            asst_tcs: list[dict[str, Any]] = []
            tool_msgs: list[dict[str, Any]] = []
            for name, args in calls_to_run:
                tool_calls_used += 1
                call_id = f"call_{tool_calls_used}"
                asst_tcs.append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": json.dumps(args, ensure_ascii=False),
                        },
                    }
                )
                obs = executor.execute(name, args)
                tool_msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": name,
                        "content": json.dumps(obs, ensure_ascii=False),
                    }
                )
            if method in paper.ARRAY + paper.TEXT:
                messages.append({"role": "assistant", "content": _strip_special_tokens(turn_outputs[-1])})
                results = [json.loads(m["content"]) for m in tool_msgs]
                messages.append({"role": "user", "content": "Tool observations: " + json.dumps(results)})
            else:
                messages.append({"role": "assistant", "content": "", "tool_calls": asst_tcs})
                messages.extend(tool_msgs)
            continue

        if diagnosis:
            # The planner stopped. Discard its prose and forward only actual observations.
            final = DiagnosisMessages(_initial_messages(row, diagnosis))
            final[-1]["content"] += "\n\nTool observations (JSON):\n" + json.dumps(
                executor.observations, ensure_ascii=False)
            final_raw_text, in_toks, out_toks, latency_ms = yield final
            llm_turns += 1
            total_in_toks += in_toks
            total_out_toks += out_toks
            total_latency_ms += latency_ms
            turn_outputs.append(final_raw_text)
            break

        # No valid <tool_call> emitted -> final answer turn
        final_raw_text = gen_text
        _, _, parsed_ok = _parse_diagnosis_json(gen_text)
        if not parsed_ok and retries_used < max_retries:
            retries_used += 1
            messages.append(
                {"role": "assistant", "content": _strip_special_tokens(gen_text)}
            )
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Return ONLY a valid raw JSON DiagnosisOutput object with keys "
                        '"status", "action_code", "evidence_ids", and non-empty "summary".'
                    ),
                }
            )
            continue
        break
    else:
        if not final_raw_text and turn_outputs:
            final_raw_text = turn_outputs[-1]
        if not _parse_diagnosis_json(final_raw_text)[2]:
            budget_exhausted = True

    scores = _score_rollout(
        row=row,
        turn1_calls=turn1_calls,
        observations=executor.observations,
        final_raw_text=final_raw_text,
        budget_exhausted=budget_exhausted,
        turn_tool_batches=turn_tool_batches,
    )

    if malformed:
        for key in (
            "plan_ok",
            "tool_set_ok",
            "call_multiset_ok",
            "t1_timing_ok",
            "t1_tool_ok",
            "t1_exact_call_ok",
            "batch_match",
        ):
            scores[key] = False
    return {
        "malformed_call": malformed,
        "idx": idx,
        "case_id": row.get("case_id", row.get("row_idx", idx)),
        "group_id": row.get("group_id"),
        "turn_batches": turn_tool_batches,
        "query_type": row["query_type"],
        "tool_needed": bool(row["tool_needed"]),
        "scenario_hint": str(row.get("scenario_hint") or ""),
        "unseen_combo": bool(row.get("unseen_combo", False)),
        "turn1_calls": [[n, a] for n, a in turn1_calls],
        "observations": executor.observations,
        **scores,
        "num_tool_calls": len(executor.observations),
        "num_llm_turns": llm_turns,
        "retries_used": retries_used,
        "total_input_tokens": total_in_toks,
        "total_output_tokens": total_out_toks,
        "total_latency_ms": round(total_latency_ms, 2),
        "final_raw_output": final_raw_text,
        "turn_outputs": turn_outputs,
    }


def _run_closed_loop_case(row, idx, system_prompt, model, tokenizer, torch_mod,
                          *, max_new_tokens=1024, **limits):
    steps = _case_steps(row, idx, system_prompt, **limits)
    messages = next(steps)
    while True:
        output = _generate_one_turn(model=model, tokenizer=tokenizer, messages=messages,
                                    tools=None if isinstance(messages, DiagnosisMessages) else row["tools"], max_new_tokens=max_new_tokens, torch_mod=torch_mod)
        try:
            messages = steps.send(output)
        except StopIteration as done:
            return done.value


def rollouts(rows, system, model, tokenizer, torch_mod, *, batch_size=1,
             max_new_tokens=256, method=None, **limits):
    """Left-pad active requests and remove completed cases between rounds."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if batch_size == 1 and not method:
        for i, row in enumerate(rows):
            yield _run_closed_loop_case(row, i, system, model, tokenizer, torch_mod,
                                        max_new_tokens=max_new_tokens, **limits)
        return
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id
    eos = model.generation_config.eos_token_id
    stops = set(eos if isinstance(eos, list) else [eos])
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start+batch_size]
        steps = [_case_steps(row, start+i, system, method=method, **limits) for i, row in enumerate(chunk)]
        active = {i: next(step) for i, step in enumerate(steps)}
        results = [None] * len(chunk)
        first_ids = {}
        while active:
            texts = [paper.render(tokenizer, msgs,
                                  None if isinstance(msgs, DiagnosisMessages) else chunk[i]["tools"],
                                  method) for i, msgs in active.items()]
            inputs = tokenizer(texts, padding=True, padding_side="left",
                               return_tensors="pt").to(model.device)
            width = inputs["input_ids"].shape[1]
            lengths = inputs["attention_mask"].sum(1).tolist()
            t0 = time.perf_counter()
            with torch_mod.inference_mode():
                tokens = model.generate(**inputs, do_sample=False, use_cache=True,
                    max_new_tokens=max_new_tokens, pad_token_id=pad)[:, width:].tolist()
            # Each active case experienced the entire batch turn latency.
            elapsed = (time.perf_counter() - t0) * 1000
            for i, seq, length in zip(list(active), tokens, lengths, strict=True):
                end = next((j+1 for j,t in enumerate(seq) if t in stops), len(seq))
                first_ids.setdefault(i, seq[:min(end, 12)])
                output = tokenizer.decode(seq[:end], skip_special_tokens=False)
                try:
                    active[i] = steps[i].send((output, length, end, elapsed))
                except StopIteration as done:
                    results[i] = done.value
                    results[i]["first_output_token_ids"] = first_ids[i]
                    del active[i]
        yield from results


def _eval_one_profile(
    profile_name: str,
    model_path: str,
    system_prompt: str,
    test_rows: list[dict[str, Any]],
    monitor: GpuEnergyMonitor,
    logs_dir: Path,
    *,
    batch_size: int = 1,
    warmup_queries: int = 3,
    max_tool_calls: int = 6,
    max_retries: int = 0,
    max_new_tokens: int = 1024,
) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    diagnosis = Path("prompts/diagnosis.md").read_text() if profile_name in ("staged", *paper.ARRAY) else None
    method = profile_name if profile_name in paper.METHODS else None
    if method:
        test_rows = [dict(r, tools=paper.tools_for(method, r["tools"])) for r in test_rows]
    monitor.set_phase(f"load_{profile_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()

    if method:
        sample = paper.render(tokenizer, _initial_messages(test_rows[0], system_prompt),
                              test_rows[0]["tools"], method)
        (logs_dir / f"input_{profile_name}.txt").write_text(sample)
    if warmup_queries > 0 and test_rows:
        monitor.set_phase(f"warmup_{profile_name}")
        warm_cap = min(64, max_new_tokens)
        for w_idx in range(warmup_queries):
            w_row = test_rows[w_idx % len(test_rows)]
            w_msgs = _initial_messages(w_row, system_prompt)
            if w_idx == 0 and not method:
                rendered = tokenizer.apply_chat_template(
                    w_msgs, tools=w_row["tools"], tokenize=False,
                    add_generation_prompt=True, enable_thinking=False,
                )
                (logs_dir / f"input_{profile_name}.txt").write_text(rendered)
            _generate_one_turn(
                model=model,
                tokenizer=tokenizer,
                messages=w_msgs,
                tools=w_row["tools"],
                max_new_tokens=warm_cap, method=method,
                torch_mod=torch,
            )

    monitor.set_phase(f"eval_{profile_name}")
    pred_path = logs_dir / f"eval_predictions_{profile_name}.jsonl"
    results: list[dict[str, Any]] = []
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)

    with pred_path.open("w", encoding="utf-8") as fh:
        cases = rollouts(test_rows, system_prompt, model, tokenizer, torch,
                         batch_size=batch_size, max_tool_calls=max_tool_calls, diagnosis=diagnosis, method=method,
                         max_retries=max_retries, max_new_tokens=max_new_tokens)
        for idx, rec in enumerate(cases):
            row = test_rows[idx]
            results.append(rec)
            by_type[row["query_type"]].append(rec)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()

            if (idx + 1) % 50 == 0 or (idx + 1) == len(test_rows):
                cur = _aggregate(results)
                print(
                    f"[{profile_name}] {idx + 1}/{len(test_rows)} | "
                    f"tool_f1={cur['tool_f1']:.3f} "
                    f"diag_f1={cur['diagnosis_macro_f1']:.3f} "
                    f"pass_rate={cur['pass_rate']:.3f} "
                    f"fmt={cur['format_accuracy']:.3f}",
                    flush=True,
                )

    del model
    torch.cuda.empty_cache()

    unresolved_rows = [r for r in results if r["gold_status"] == "unresolved"]
    unseen_combo_rows = [r for r in results if r["unseen_combo"]]
    dag_drilldown_rows = [r for r in results if r.get("dag_kind") == "dag_drilldown"]
    dag_early_stop_rows = [r for r in results if r.get("dag_kind") == "dag_early_stop"]
    prompt_sha256 = hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()
    e2e_exact_n = sum(1 for r in results if r["e2e_exact_ok"])
    t1_exact_n = sum(1 for r in results if r["t1_exact_call_ok"])

    return {
        "model_path": model_path,
        **({"diagnosis_sha256": hashlib.sha256(diagnosis.encode()).hexdigest()} if diagnosis else {}),
        "system_prompt_chars": len(system_prompt),
        "system_prompt_sha256": prompt_sha256,
        "e2e_exact_count": e2e_exact_n,
        "strict_success_count": sum(r["e2e_strict_ok"] for r in results),
        "t1_exact_count": t1_exact_n,
        "overall": _aggregate(results),
        "by_query_type": {qt: _aggregate(rs) for qt, rs in sorted(by_type.items())},
        "slices": {
            "complex": _aggregate(
                [r for r in results if r["expected_tool_count"] >= 2 or r["dag_kind"]]
            ),
            "with_tools": _aggregate([r for r in results if r["tool_needed"]]),
            "unresolved": _aggregate(unresolved_rows),
            "unseen_combo": _aggregate(unseen_combo_rows),
            "dag_drilldown": _aggregate(dag_drilldown_rows),
            "dag_early_stop": _aggregate(dag_early_stop_rows),
        },
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sweeps = parser.add_mutually_exclusive_group()
    sweeps.add_argument("--grounding-study", action="store_true")
    sweeps.add_argument("--branch-study", action="store_true")
    sweeps.add_argument("--refine", action="store_true", help="Compare prompt repairs on validation only")
    sweeps.add_argument("--ablation", action="store_true", help="Run the frozen v6 validation prompt sweep")
    parser.add_argument("--gpu-index", type=int, default=None)
    parser.add_argument("--base-model", default="Qwen/Qwen3-1.7B")
    parser.add_argument(
        "--lora-merged", type=Path, default=Path("outputs/qwen3-1.7b-n12-lora/merged")
    )
    parser.add_argument(
        "--test-jsonl", type=Path, default=Path("data/sft_qwen3/test.jsonl")
    )
    parser.add_argument("--base-prompt", type=Path, default=Path("prompts/base.md"))
    parser.add_argument("--no-system-prompt", action="store_true",
                        help="Omit N12 instructions; retain native tool schemas and chat template")
    parser.add_argument("--long-prompt", type=Path, default=Path("prompts/prompt.md"))
    parser.add_argument(
        "--logs-dir", type=Path, default=Path("outputs/qwen3-1.7b-n12-lora/logs")
    )
    parser.add_argument(
        "--profiles",
        nargs="+",
        choices=("base", "prompt", "lora", "staged", *paper.METHODS),
        default=["base", "prompt", "lora"],
        help="Evaluation profiles to run sequentially in one thermally warmed session (default: base prompt lora)",
    )
    parser.add_argument("--idle-baseline-s", type=float, default=5.0)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--warmup-queries", type=int, default=3)
    parser.add_argument("--max-tool-calls", type=int, default=6)
    parser.add_argument("--max-retries", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--expected-base-sha256", default=None)
    args = parser.parse_args(argv)
    if args.max_tool_calls < 1:
        parser.error(f"--max-tool-calls must be >= 1, got {args.max_tool_calls}")
    if args.warmup_queries < 0:
        parser.error(f"--warmup-queries must be >= 0, got {args.warmup_queries}")
    if set(args.profiles).intersection(paper.METHODS) and (args.max_retries or args.no_system_prompt):
        parser.error("Paper runs use fixed prompts and zero retries")
    if "staged" in args.profiles and (args.max_retries or args.no_system_prompt):
        parser.error("Staged runs require both prompts and zero retries")
    if args.no_system_prompt and ("prompt" in args.profiles or args.max_retries or args.expected_base_sha256):
        parser.error("No-system runs require base/lora only, no prompt hash and zero retries")
    if args.max_retries < 0:
        parser.error(f"--max-retries must be >= 0, got {args.max_retries}")
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    variants = (ablation.grounding_study() if args.grounding_study else
                ablation.branch_study() if args.branch_study else
                ablation.refinement() if args.refine else ablation.prompts() if args.ablation else {})
    selected_profiles = list(variants) if variants else list(dict.fromkeys(args.profiles))

    if args.gpu_index is None:
        gpu_idx, gpu_name, _ = select_best_gpu()
    else:
        gpu_idx = args.gpu_index
        gpu_name, _ = query_gpu_info(gpu_idx)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    print(
        f"Evaluating on physical GPU {gpu_idx}: {gpu_name} (profiles={selected_profiles})",
        flush=True,
    )

    manifest_path = args.test_jsonl.with_name("manifest.json")
    if variants and (not manifest_path.exists() or args.test_jsonl.name != "val.jsonl"
                     or args.no_system_prompt or args.max_retries or not args.warmup_queries):
        raise ValueError("Ablations require validation, warmup and zero retries")
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        actual = hashlib.sha256(args.test_jsonl.read_bytes()).hexdigest()
        if actual != manifest["sha256"][args.test_jsonl.stem]:
            raise ValueError("Dataset digest mismatch")
    if (
        "lora" in selected_profiles
        and manifest_path.exists()
        and args.test_jsonl.stem == "test"
    ):
        training_file = args.lora_merged.parent / "logs/train_energy_summary.json"
        if (
            not (args.lora_merged / "config.json").exists()
            or not training_file.exists()
        ):
            raise ValueError(
                "Train and merge the LoRA model before running all three profiles"
            )
        training = json.loads(training_file.read_text())
        if (
            training["dataset_sha256"] != manifest["sha256"]
            or training["model_id"] != args.base_model
        ):
            raise ValueError(
                "Training run and benchmark do not share the same dataset and backbone"
            )
    test_rows = [
        json.loads(line)
        for line in args.test_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for idx, row in enumerate(test_rows):
        _validate_row_tools(row, idx)

    base_sys: str | None = None
    long_sys: str | None = None
    if args.no_system_prompt:
        base_sys = ""
    elif "base" in selected_profiles or "lora" in selected_profiles:
        base_sys = args.base_prompt.read_text(encoding="utf-8")
        if args.expected_base_sha256 is not None:
            actual_sha = hashlib.sha256(base_sys.encode("utf-8")).hexdigest()
            if actual_sha != args.expected_base_sha256:
                raise ValueError(
                    f"Base prompt sha256 mismatch: expected {args.expected_base_sha256}, got {actual_sha}"
                )
    if "prompt" in selected_profiles:
        long_sys = args.long_prompt.read_text(encoding="utf-8")

    if (
        manifest_path.exists()
        and not args.no_system_prompt
        and base_sys is not None
        and any(r["messages"][0]["content"] != base_sys for r in test_rows)
    ):
        raise ValueError("Prompt differs from the frozen short prompt")
    args.logs_dir.mkdir(parents=True, exist_ok=True)
    monitor = GpuEnergyMonitor(
        gpu_index=gpu_idx,
        sample_interval_s=0.5,
        sample_log_path=args.logs_dir / "eval_power_samples.jsonl",
    )
    if args.idle_baseline_s > 0:
        monitor.start(phase="idle_baseline")
    else:
        monitor.start(phase="eval_init")

    profiles: dict[str, Any] = {}
    try:
        if args.idle_baseline_s > 0:
            print(
                f"Measuring idle GPU baseline for {args.idle_baseline_s:.1f}s...",
                flush=True,
            )
            time.sleep(args.idle_baseline_s)
            monitor.set_phase("eval_init")

        for name in selected_profiles:
            system = long_sys if name == "prompt" else base_sys
            if name == "staged":
                system = Path("prompts/router.md").read_text()
            if name in paper.METHODS:
                system = paper.system_for(name)
            if variants:
                system = variants[name]
            assert system is not None
            profiles[name] = _eval_one_profile(
                name,
                str(args.lora_merged) if name == "lora" else args.base_model,
                system,
                test_rows,
                monitor,
                args.logs_dir,
                batch_size=args.eval_batch_size,
                warmup_queries=args.warmup_queries,
                max_tool_calls=args.max_tool_calls,
                max_retries=args.max_retries,
                max_new_tokens=args.max_new_tokens,
            )
    finally:
        energy = monitor.stop()

    idle_w = energy.get("idle_avg_power_w")
    if idle_w is None:
        idle_phase = energy.get("phases", {}).get("idle_baseline", {})
        if isinstance(idle_phase, dict) and "avg_power_w" in idle_phase:
            idle_w = idle_phase["avg_power_w"]

    # Attach gross and idle-subtracted net dynamic energy efficiency metrics per profile
    for name, report in profiles.items():
        ph_energy = energy.get("phases", {}).get(f"eval_{name}", {})
        e_j = float(ph_energy.get("energy_j", 0.0))
        dur_s = float(ph_energy.get("duration_s", 0.0))
        net_e_j = ph_energy.get("net_dynamic_energy_j")
        if net_e_j is None and idle_w is not None:
            net_e_j = compute_net_dynamic_energy_j(e_j, dur_s, float(idle_w))
        n = int(report["overall"]["count"])
        e2e_n = int(report["e2e_exact_count"])
        strict_n = report["strict_success_count"]
        report["joules_per_strict_success"] = (
            round(e_j / strict_n, 3) if strict_n else None
        )
        report["energy"] = {
            **ph_energy,
            "net_dynamic_energy_j": net_e_j,
            "joules_per_query": round(e_j / n, 3) if n else None,
            "joules_per_e2e_correct": round(e_j / e2e_n, 3) if e2e_n else None,
            "net_joules_per_query": round(float(net_e_j) / n, 3)
            if (n and net_e_j is not None)
            else None,
            "net_joules_per_e2e_correct": round(float(net_e_j) / e2e_n, 3)
            if (e2e_n and net_e_j is not None)
            else None,
        }

    final = {
        "gpu_index": gpu_idx,
        "gpu_name": gpu_name,
        "test_cases": len(test_rows),
        "dataset_sha256": hashlib.sha256(args.test_jsonl.read_bytes()).hexdigest(),
        "config": {
            "profiles": selected_profiles,
            **({"split": "val", "ablation": True, "refine": args.refine, "branch_study": args.branch_study, "grounding_study": args.grounding_study} if variants else {}),
            "no_system_prompt": args.no_system_prompt,
            "eval_batch_size": args.eval_batch_size,
            "warmup_queries": args.warmup_queries,
            "max_tool_calls": args.max_tool_calls,
            "max_retries": args.max_retries,
            "max_new_tokens": args.max_new_tokens,
            "idle_baseline_s": args.idle_baseline_s,
        },
        "idle_baseline": energy.get("phases", {}).get("idle_baseline", {}),
        "idle_avg_power_w": idle_w,
        "profiles": profiles,
        "energy_raw": energy,
    }
    # Report the same cases for every profile, including partial successes.
    import csv

    fields = [
        "tool_set_accuracy",
        "plan_accuracy",
        "batch_match_accuracy",
        "diagnosis_accuracy",
        "e2e_strict_accuracy",
        "avg_tool_calls",
        "avg_llm_turns",
        "avg_latency_ms",
    ]
    with (args.logs_dir / "comparison.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["profile", "subset", "count", *fields])
        for name, result in profiles.items():
            for subset, scores in {
                "overall": result["overall"],
                "complex": result["slices"]["complex"],
                **result["by_query_type"],
            }.items():
                if scores["count"]:
                    writer.writerow(
                        [name, subset, scores["count"], *(scores[k] for k in fields)]
                    )
    out_path = args.logs_dir / "eval_summary.json"
    out_path.write_text(
        json.dumps(final, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print((args.logs_dir / "comparison.csv").read_text(), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
