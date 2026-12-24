"""Six-tool replay fixtures and diagnosis rules."""

from __future__ import annotations

import json
import random
import re
from datetime import datetime, timedelta, timezone
from typing import Any

N12_TELEMETRY_TOOLS: tuple[str, ...] = (
    "get_service_health",
    "get_process_memory_history",
    "get_gpu_and_power",
    "get_jetson_status",
    "get_top_processes",
    "get_service_logs_tail",
)

N12_CHECK_NAMES: tuple[str, ...] = (
    "service_health",
    "process_memory",
    "gpu_and_power",
    "jetson_status",
    "top_processes",
    "service_logs",
)

N12_TOOL_TO_CHECK: dict[str, str] = {
    "get_service_health": "service_health",
    "get_process_memory_history": "process_memory",
    "get_gpu_and_power": "gpu_and_power",
    "get_jetson_status": "jetson_status",
    "get_top_processes": "top_processes",
    "get_service_logs_tail": "service_logs",
}

N12_CHECK_TO_TOOL: dict[str, str] = {v: k for k, v in N12_TOOL_TO_CHECK.items()}

N12_SCENARIOS: tuple[str, ...] = (
    "healthy",
    "memory_growth",
    "service_unresponsive",
    "high_load",
    "thermal_warning",
    "info",
    "unresolved",
)

N12_DAG_DRILLDOWN_EDGES: tuple[tuple[str, str], ...] = (
    ("get_service_health", "get_service_logs_tail"),
    ("get_process_memory_history", "get_top_processes"),
    ("get_jetson_status", "get_gpu_and_power"),
    ("get_jetson_status", "get_top_processes"),
    ("get_gpu_and_power", "get_jetson_status"),
    ("get_top_processes", "get_process_memory_history"),
)
N12_DAG_ENTRY_NODES: tuple[str, ...] = tuple(
    dict.fromkeys(u for u, _ in N12_DAG_DRILLDOWN_EDGES)
)
_SUMMARY_PID_RE = re.compile(
    r"\b(?:pid|process)\s*(?:id)?\s*[=:#]?\s*(\d+)\b",
    re.IGNORECASE,
)


_SUMMARY_NAMED_PROCESS_RE = re.compile(
    r"\b("
    r"deepstream|tensorrt|triton|nginx|redis|postgres|mysql|docker|uvicorn|gunicorn|"
    r"ffmpeg|gstreamer|nv_omx|yolo|pytorch|onnx|ros2?|vllm|llama[- ]?server|"
    r"inference[- ]?daemon|camera[- ]?daemon|video[- ]?pipeline|detection[- ]?service|"
    r"streaming[- ]?service|web[- ]?server|api[- ]?server|backend[- ]?worker|"
    r"worker[- ]?daemon|node\.?js|flask|fastapi|celery|kafka|mosquitto|mqtt"
    r")\b",
    re.I,
)


def find_hallucinated_process_names(
    summary: Any,
    observations: list[dict[str, Any]],
) -> list[str]:
    """Return named processes/apps cited in ``summary`` that never appear in ``observations``."""
    if not isinstance(summary, str) or not summary.strip():
        return []
    obs_text = json.dumps(
        observations if isinstance(observations, list) else [],
        ensure_ascii=False,
    ).lower()
    hallucinated: list[str] = []
    for match in _SUMMARY_NAMED_PROCESS_RE.finditer(summary):
        token = match.group(1)
        if token.lower() not in obs_text and token not in hallucinated:
            hallucinated.append(token)
    return hallucinated


def find_hallucinated_pids(
    summary: Any,
    observations: list[dict[str, Any]],
) -> list[str]:
    """Return numeric PIDs cited in ``summary`` that never appear in ``observations``."""
    if not isinstance(summary, str) or not summary.strip():
        return []
    obs_text = json.dumps(
        observations if isinstance(observations, list) else [],
        ensure_ascii=False,
    )
    hallucinated: list[str] = []
    for match in _SUMMARY_PID_RE.finditer(summary):
        pid_num = match.group(1)
        if not re.search(rf"(?<!\d){re.escape(pid_num)}(?!\d)", obs_text):
            if pid_num not in hallucinated:
                hallucinated.append(pid_num)
    return hallucinated


_VALID_WIRE_OUTCOMES: tuple[str, ...] = ("answered", "replied", "unresolved")
_VALID_DIAGNOSIS_STATUSES: tuple[str, ...] = (
    "healthy",
    "memory_growth",
    "service_unresponsive",
    "high_load",
    "thermal_warning",
    "info",
    "unresolved",
)
_VALID_ACTION_CODES: tuple[str, ...] = (
    "none",
    "inspect_service",
    "inspect_memory",
    "inspect_hardware",
    "collect_more_data",
)

_HEALTHY_HTTP_STATES: frozenset[str] = frozenset({"healthy", "responding", "ok"})
_ERROR_LOG_RE = re.compile(
    r"\b(error|err|exception|traceback|critical|fatal|fail(?:ed)?|timeout|refused)\b",
    re.IGNORECASE,
)
_FATAL_LOG_RE = re.compile(
    r"\b(unavailable|timeout|timed\s+out|refused|connection\s+refused|crash(?:ed)?|panic|segfault|oom|fatal|5\d\d)\b",
    re.IGNORECASE,
)
_MULTI_SENTENCE_RE = re.compile(r"[.!?]\s+[A-Z]")

_UNAVAILABLE_ERRORS: dict[str, tuple[str, ...]] = {
    "get_service_health": (
        "Health port is unconfigured",
        "Health probe failed: OSError: Network is unreachable",
    ),
    "get_process_memory_history": (
        "Target PID is unconfigured",
        "Cannot read /proc/4812/status: FileNotFoundError: process exited",
        "Target process changed during sampling",
    ),
    "get_gpu_and_power": (
        "Jetson GPU and INA3221 power sysfs telemetry are unavailable",
        "Cannot read /sys/class/hwmon INA3221 sensors: PermissionError",
    ),
    "get_jetson_status": (
        "Linux /proc status files are unavailable",
        "Cannot read /proc/loadavg: OSError",
    ),
    "get_top_processes": (
        "ps command failed: exit code 1",
        "Failed to invoke ps: TimeoutExpired",
    ),
    "get_service_logs_tail": (
        "Service log path is unconfigured",
        "Cannot read service log /var/log/n12-service.log: FileNotFoundError",
    ),
}


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def parse_expected_tools(tool_name_field: Any) -> list[str]:
    """Parse a single or comma-separated ``tool_name`` field into sorted unique tool names."""
    if tool_name_field is None:
        return []
    if isinstance(tool_name_field, (list, tuple, set)):
        raw_items = [str(x).strip() for x in tool_name_field if str(x).strip()]
    else:
        raw_items = [
            part.strip() for part in str(tool_name_field).split(",") if part.strip()
        ]
    return sorted(dict.fromkeys(raw_items))


def derive_ground_truth(
    observations: list[dict[str, Any]],
    tool_needed: bool,
) -> tuple[str, str, list[str]]:
    """Deterministically derive ``(status, action_code, evidence_ids)`` from observations.

    Priority order (strict 6-tool core Jetson thresholds):
      1. ``not tool_needed`` (0 tool calls) -> ``("info", "none", [])``.
      2. Empty observations (when ``tool_needed=True``), any observation with ``ok is False``,
         unrecognized tool name, or insufficient samples (``< 3`` for ``process_memory``)
         -> ``("unresolved", "collect_more_data", ok_evidence_ids)``.
      3. ``service_health`` unavailable/error/``ok_http == False``/``http_status is None``/``>= 500``,
         OR ``service_logs`` fatal timeout/refused/5xx (or ``error_count >= 3``)
         -> ``("service_unresponsive", "inspect_service", ok_evidence_ids)``.
      4. ``jetson_status`` thermal zone temperature ``>= 80.0`` C / ``throttling is True``
         -> ``("thermal_warning", "inspect_hardware", ok_evidence_ids)``.
      5. ``process_memory`` steady RSS growth (``len(rss) >= 3``, ``>= 15%``,
         ``strict_inc >= len(rss) - 2``)
         -> ``("memory_growth", "inspect_memory", ok_evidence_ids)``.
      6. ``gpu_and_power`` ``gpu_load_percent >= 80.0``,
         OR ``top_processes`` max ``cpu_percent >= 80.0``,
         OR ``jetson_status`` ``load_1m >= 4.0``
         -> ``("high_load", "inspect_hardware", ok_evidence_ids)``.
      7. Otherwise (telemetry called, ``ok=True``, all metrics normal)
         -> ``("healthy", "none", ok_evidence_ids)``.

    Never returns ``status="info"`` when ``tool_needed=True``.
    """
    if not tool_needed:
        return ("info", "none", [])

    obs_list = observations if isinstance(observations, list) else []
    ok_evidence_ids: list[str] = [
        str(obs["evidence_id"]).strip()
        for obs in obs_list
        if isinstance(obs, dict)
        and obs.get("ok") is True
        and isinstance(obs.get("evidence_id"), str)
        and obs["evidence_id"].strip()
    ]

    if not obs_list:
        return ("unresolved", "collect_more_data", ok_evidence_ids)

    collected_checks: list[tuple[str, dict[str, Any]]] = []
    has_failure = False

    for obs in obs_list:
        if not isinstance(obs, dict) or obs.get("ok") is not True:
            has_failure = True
            continue
        tool = obs.get("tool")
        data = obs.get("data")
        if not isinstance(data, dict):
            has_failure = True
            continue

        if isinstance(tool, str) and tool in N12_TOOL_TO_CHECK:
            collected_checks.append((N12_TOOL_TO_CHECK[tool], data))
        elif isinstance(tool, str) and tool in N12_CHECK_NAMES:
            collected_checks.append((tool, data))
        else:
            has_failure = True

    if has_failure or not collected_checks:
        return ("unresolved", "collect_more_data", ok_evidence_ids)

    # Priority 2 (continued): insufficient samples for time-series probes
    for chk_name, chk_data in collected_checks:
        if chk_name == "process_memory":
            rss = chk_data.get("rss_kib")
            if (
                not isinstance(rss, list)
                or len(rss) < 3
                or not all(_is_number(x) for x in rss)
            ):
                return ("unresolved", "collect_more_data", ok_evidence_ids)

    # Priority 3: service_unresponsive
    for chk_name, chk_data in collected_checks:
        if chk_name == "service_health":
            state = chk_data.get("state")
            ok_http = chk_data.get("ok_http")
            http_status = chk_data.get("http_status")
            bad_state = (
                state is not None
                and str(state).strip().lower() not in _HEALTHY_HTTP_STATES
            )
            bad_http = (
                ok_http is False
                or http_status is None
                or (_is_number(http_status) and float(http_status) >= 500.0)
            )
            if bad_state or bad_http:
                return ("service_unresponsive", "inspect_service", ok_evidence_ids)
        elif chk_name == "service_logs":
            lines = (
                chk_data.get("lines") if isinstance(chk_data.get("lines"), list) else []
            )
            err_count = chk_data.get("error_count")
            if not isinstance(err_count, int) or isinstance(err_count, bool):
                err_count = sum(
                    1
                    for ln in lines
                    if isinstance(ln, str) and _ERROR_LOG_RE.search(ln)
                )
            has_fatal = any(
                isinstance(ln, str) and _FATAL_LOG_RE.search(ln) for ln in lines
            )
            if err_count >= 3 or (err_count >= 1 and has_fatal):
                return ("service_unresponsive", "inspect_service", ok_evidence_ids)

    # Priority 4: thermal_warning
    for chk_name, chk_data in collected_checks:
        if chk_data.get("throttling") is True:
            return ("thermal_warning", "inspect_hardware", ok_evidence_ids)
        temps = chk_data.get("temperatures_c")
        if isinstance(temps, dict):
            for temp_val in temps.values():
                if _is_number(temp_val) and float(temp_val) >= 80.0:
                    return ("thermal_warning", "inspect_hardware", ok_evidence_ids)
        nvme_temp = chk_data.get("nvme_temp_c")
        if _is_number(nvme_temp) and float(nvme_temp) >= 80.0:
            return ("thermal_warning", "inspect_hardware", ok_evidence_ids)

    # Priority 5: memory_growth
    for chk_name, chk_data in collected_checks:
        if chk_name == "process_memory":
            rss_vals = [float(x) for x in chk_data["rss_kib"]]
            growth_ratio = (rss_vals[-1] - rss_vals[0]) / max(1.0, rss_vals[0])
            strict_inc = sum(
                1 for i in range(len(rss_vals) - 1) if rss_vals[i + 1] > rss_vals[i]
            )
            if growth_ratio >= 0.15 and strict_inc >= len(rss_vals) - 2:
                return ("memory_growth", "inspect_memory", ok_evidence_ids)

    # Priority 6: high_load
    for chk_name, chk_data in collected_checks:
        if chk_name == "gpu_and_power":
            gpu_load = chk_data.get("gpu_load_percent")
            if _is_number(gpu_load) and float(gpu_load) >= 80.0:
                return ("high_load", "inspect_hardware", ok_evidence_ids)
        elif chk_name == "top_processes":
            procs = chk_data.get("processes")
            if isinstance(procs, list) and any(
                isinstance(p, dict)
                and _is_number(p.get("cpu_percent"))
                and float(p["cpu_percent"]) >= 80.0
                for p in procs
            ):
                return ("high_load", "inspect_hardware", ok_evidence_ids)
        elif chk_name == "jetson_status":
            load_1m = chk_data.get("load_1m")
            if _is_number(load_1m) and float(load_1m) >= 4.0:
                return ("high_load", "inspect_hardware", ok_evidence_ids)

    # Priority 7: healthy
    return ("healthy", "none", ok_evidence_ids)


def make_randomized_snapshot(
    scenario: str,
    rng: random.Random,
    *,
    target_tools: list[str] | tuple[str, ...] | str | None = None,
    target_tool: str | None = None,
    fail_tools: list[str] | None = None,
) -> dict[str, Any]:
    """Generate realistic, JSON-serializable, non-borderline telemetry for all 6 core N12 tools."""
    if scenario not in N12_SCENARIOS:
        raise ValueError(
            f"Unknown scenario {scenario!r}; expected one of {N12_SCENARIOS}"
        )

    effective = "healthy" if scenario in ("unresolved", "info") else scenario

    # 1. Service health
    if effective == "service_unresponsive":
        health_reason = rng.choice(["timeout", "ConnectionRefusedError"])
        service_health: dict[str, Any] = {
            "state": "unavailable",
            "http_status": None,
            "reason": health_reason,
        }
        latency_ms = 1000.0
    elif effective == "high_load":
        latency_ms = round(rng.uniform(28.0, 82.0), 1)
        service_health = {
            "state": "responding",
            "http_status": 200,
            "latency_ms": latency_ms,
        }
    elif effective == "thermal_warning":
        latency_ms = round(rng.uniform(15.0, 42.0), 1)
        service_health = {
            "state": "responding",
            "http_status": 200,
            "latency_ms": latency_ms,
        }
    elif effective == "memory_growth":
        latency_ms = round(rng.uniform(4.5, 13.5), 1)
        service_health = {
            "state": "responding",
            "http_status": 200,
            "latency_ms": latency_ms,
        }
    else:
        latency_ms = round(rng.uniform(2.0, 11.5), 1)
        service_health = {
            "state": "responding",
            "http_status": 200,
            "latency_ms": latency_ms,
        }

    # 2. Process memory history (10 samples so samples=3..10 slices cleanly)
    mem_offsets = [round(i * 0.5, 1) for i in range(10)]
    if effective == "memory_growth":
        start_rss = rng.randint(16_000, 64_000)
        # Step >= 14% of start_rss per interval guarantees >= +28% monotonic rise even for samples=3
        # and ~+56%..+80% over default samples=5.
        base_step = max(2_400, int(round(start_rss * rng.uniform(0.14, 0.20))))
        rss_kib: list[int] = [start_rss]
        for _ in range(9):
            rss_kib.append(rss_kib[-1] + base_step + rng.randint(120, 750))
    elif effective == "high_load":
        base_rss = rng.randint(155_000, 265_000)
        max_jitter = max(40, int(base_rss * 0.012))
        rss_kib = [base_rss + rng.randint(-max_jitter, max_jitter) for _ in range(10)]
    else:
        # Include both normal and high-but-flat RSS values in healthy to reinforce anti-bias.
        base_rss = (
            rng.randint(14_000, 180_000)
            if effective == "healthy"
            else rng.randint(14_000, 52_000)
        )
        max_jitter = max(40, int(base_rss * 0.012))
        rss_kib = [base_rss + rng.randint(-max_jitter, max_jitter) for _ in range(10)]
    process_memory: dict[str, Any] = {
        "offsets_s": mem_offsets,
        "rss_kib": rss_kib,
        "delta_kib": rss_kib[-1] - rss_kib[0],
    }

    # 3. GPU and INA3221 power rails
    if effective == "high_load":
        gpu_load = round(rng.uniform(85.5, 98.8), 1)
        gpu_freq = rng.choice([918.0, 1020.0])
        vdd_cpu_gpu_cv = rng.randint(9_600, 12_800)
        vdd_soc = rng.randint(1_950, 2_450)
        vdd_in = vdd_cpu_gpu_cv + vdd_soc + rng.randint(4_600, 6_400)
        power_mode = rng.choice(["25W", "MAXN"])
    elif effective == "thermal_warning":
        gpu_load = round(rng.uniform(52.0, 70.0), 1)
        gpu_freq = rng.choice([714.0, 816.0, 918.0])
        vdd_cpu_gpu_cv = rng.randint(10_400, 13_200)
        vdd_soc = rng.randint(2_050, 2_550)
        vdd_in = vdd_cpu_gpu_cv + vdd_soc + rng.randint(4_800, 6_400)
        power_mode = rng.choice(["25W", "MAXN"])
    elif effective == "memory_growth":
        gpu_load = round(rng.uniform(12.0, 32.0), 1)
        gpu_freq = rng.choice([306.0, 408.0, 510.0])
        vdd_cpu_gpu_cv = rng.randint(1_700, 2_700)
        vdd_soc = rng.randint(1_350, 1_680)
        vdd_in = vdd_cpu_gpu_cv + vdd_soc + rng.randint(3_800, 4_900)
        power_mode = rng.choice(["15W", "25W"])
    elif effective == "service_unresponsive":
        gpu_load = round(rng.uniform(1.2, 8.5), 1)
        gpu_freq = 306.0
        vdd_cpu_gpu_cv = rng.randint(700, 1_250)
        vdd_soc = rng.randint(1_200, 1_480)
        vdd_in = vdd_cpu_gpu_cv + vdd_soc + rng.randint(3_000, 3_900)
        power_mode = rng.choice(["15W", "25W"])
    else:
        gpu_load = round(rng.uniform(5.5, 52.0), 1)
        gpu_freq = rng.choice([306.0, 408.0, 510.0])
        vdd_cpu_gpu_cv = rng.randint(1_450, 2_900)
        vdd_soc = rng.randint(1_280, 1_650)
        vdd_in = vdd_cpu_gpu_cv + vdd_soc + rng.randint(3_500, 4_600)
        power_mode = rng.choice(["15W", "25W"])

    gpu_and_power: dict[str, Any] = {
        "gpu_load_percent": gpu_load,
        "gpu_freq_mhz": gpu_freq,
        "power_mw": {
            "VDD_IN": vdd_in,
            "VDD_CPU_GPU_CV": vdd_cpu_gpu_cv,
            "VDD_SOC": vdd_soc,
        },
        "total_power_mw": vdd_in,
        "power_mode": power_mode,
    }

    # 5. Jetson board status (thermals strictly 82-94 C only in thermal_warning, load_1m >= 4.0 only in high_load)
    if effective == "thermal_warning":
        cpu_temp = round(rng.uniform(82.5, 92.5), 1)
        gpu_temp = round(rng.uniform(83.5, 94.0), 1)
        soc_temp = round(rng.uniform(82.0, 90.5), 1)
        jetson_status: dict[str, Any] = {
            "load_1m": round(rng.uniform(1.8, 3.2), 2),
            "mem_available_kib": rng.randint(3_400_000, 4_400_000),
            "disk_used_percent": round(rng.uniform(35.0, 58.0), 1),
            "temperatures_c": {
                "cpu-thermal": cpu_temp,
                "gpu-thermal": gpu_temp,
                "soc0-thermal": soc_temp,
            },
            "fan_rpm": rng.randint(4_800, 6_400),
            "nvme_temp_c": round(rng.uniform(44.0, 54.0), 1),
        }
    elif effective == "high_load":
        cpu_temp = round(rng.uniform(58.0, 72.0), 1)
        gpu_temp = round(rng.uniform(57.0, 71.0), 1)
        soc_temp = round(rng.uniform(56.0, 70.0), 1)
        jetson_status = {
            "load_1m": round(rng.uniform(4.8, 7.4), 2),
            "mem_available_kib": rng.randint(3_050_000, 4_100_000),
            "disk_used_percent": round(rng.uniform(35.0, 58.0), 1),
            "temperatures_c": {
                "cpu-thermal": cpu_temp,
                "gpu-thermal": gpu_temp,
                "soc0-thermal": soc_temp,
            },
            "fan_rpm": rng.randint(3_200, 4_400),
            "nvme_temp_c": round(rng.uniform(39.0, 46.0), 1),
        }
    elif effective == "memory_growth":
        cpu_temp = round(rng.uniform(42.0, 58.0), 1)
        gpu_temp = round(rng.uniform(41.0, 57.0), 1)
        soc_temp = round(rng.uniform(40.0, 55.0), 1)
        jetson_status = {
            "load_1m": round(rng.uniform(0.8, 2.2), 2),
            "mem_available_kib": rng.randint(2_450_000, 3_650_000),
            "disk_used_percent": round(rng.uniform(35.0, 58.0), 1),
            "temperatures_c": {
                "cpu-thermal": cpu_temp,
                "gpu-thermal": gpu_temp,
                "soc0-thermal": soc_temp,
            },
            "fan_rpm": rng.randint(2_050, 2_850),
            "nvme_temp_c": round(rng.uniform(36.0, 43.0), 1),
        }
    else:
        cpu_temp = round(rng.uniform(39.5, 61.5), 1)
        gpu_temp = round(rng.uniform(38.5, 60.5), 1)
        soc_temp = round(rng.uniform(38.0, 59.5), 1)
        jetson_status = {
            "load_1m": round(rng.uniform(0.35, 1.95), 2),
            "mem_available_kib": rng.randint(4_100_000, 5_400_000),
            "disk_used_percent": round(rng.uniform(34.0, 55.0), 1),
            "temperatures_c": {
                "cpu-thermal": cpu_temp,
                "gpu-thermal": gpu_temp,
                "soc0-thermal": soc_temp,
            },
            "fan_rpm": rng.randint(1_850, 2_800),
            "nvme_temp_c": round(rng.uniform(34.5, 44.0), 1),
        }

    # 5. Top processes (10 processes so limit=1..10 always works cleanly)
    pids = rng.sample(range(300, 9800), 10)
    if effective == "high_load":
        app_cpu = round(rng.uniform(85.5, 98.8), 1)
    elif effective == "thermal_warning":
        app_cpu = round(rng.uniform(42.0, 65.0), 1)
    elif effective == "memory_growth":
        app_cpu = round(rng.uniform(14.0, 34.0), 1)
    elif effective == "service_unresponsive":
        app_cpu = round(rng.uniform(0.3, 2.8), 1)
    else:
        app_cpu = round(rng.uniform(8.0, 44.0), 1)
    app_rss = rss_kib[-1]
    if effective == "memory_growth":
        app_rss = max(app_rss, rng.randint(240_000, 420_000))
    processes = [
        {
            "pid": pids[0],
            "comm": "llama-server",
            "cpu_percent": round(rng.uniform(9.0, 22.5), 1),
            "rss_kib": rng.randint(1_180_000, 1_720_000),
        },
        {
            "pid": pids[1],
            "comm": "n12-service",
            "cpu_percent": app_cpu,
            "rss_kib": app_rss,
        },
        {
            "pid": pids[2],
            "comm": "systemd-journald",
            "cpu_percent": round(rng.uniform(0.4, 1.8), 1),
            "rss_kib": rng.randint(36_000, 68_000),
        },
        {
            "pid": pids[3],
            "comm": "nvargus-daemon",
            "cpu_percent": round(rng.uniform(0.3, 1.5), 1),
            "rss_kib": rng.randint(28_000, 54_000),
        },
        {
            "pid": pids[4],
            "comm": "python3",
            "cpu_percent": round(rng.uniform(1.2, 4.8), 1),
            "rss_kib": rng.randint(52_000, 96_000),
        },
        {
            "pid": pids[5],
            "comm": "containerd",
            "cpu_percent": round(rng.uniform(0.5, 2.2), 1),
            "rss_kib": rng.randint(60_000, 115_000),
        },
        {
            "pid": pids[6],
            "comm": "dockerd",
            "cpu_percent": round(rng.uniform(0.6, 2.5), 1),
            "rss_kib": rng.randint(74_000, 138_000),
        },
        {
            "pid": pids[7],
            "comm": "NetworkManager",
            "cpu_percent": round(rng.uniform(0.1, 0.7), 1),
            "rss_kib": rng.randint(16_000, 28_000),
        },
        {
            "pid": pids[8],
            "comm": "tegrastats",
            "cpu_percent": round(rng.uniform(0.2, 0.9), 1),
            "rss_kib": rng.randint(6_400, 12_800),
        },
        {
            "pid": pids[9],
            "comm": "sshd",
            "cpu_percent": round(rng.uniform(0.0, 0.4), 1),
            "rss_kib": rng.randint(8_200, 15_600),
        },
    ]
    top_processes: dict[str, Any] = {"processes": processes}

    # 7. Service logs tail (fatal errors strictly in service_unresponsive so logs never contradict ground truth)
    base_dt = datetime(
        2026,
        12,
        rng.choice([5, 6, 7]),
        rng.randint(0, 23),
        rng.randint(0, 58),
        rng.randint(0, 40),
        tzinfo=timezone.utc,
    )

    def _ts(offset_s: int) -> str:
        return (base_dt + timedelta(seconds=offset_s)).strftime("%Y-%m-%dT%H:%M:%SZ")

    if effective == "service_unresponsive":
        q_depth = rng.choice([32, 48, 64, 96])
        log_lines = [
            f"{_ts(0)} INFO worker pool initialized on port 8000",
            f"{_ts(5)} WARN worker queue saturated (depth={q_depth})",
            f"{_ts(10)} ERROR health handler timeout after 1000ms",
            f"{_ts(14)} ERROR upstream socket connection refused",
        ]
    else:
        batch_ms = round(rng.uniform(12.5, 24.5), 1)
        log_lines = [
            f"{_ts(0)} INFO service started on port 8000",
            f"{_ts(4)} INFO GET /health 200 {latency_ms}ms",
            f"{_ts(9)} INFO inference batch completed in {batch_ms}ms",
            f"{_ts(14)} INFO GET /health 200 {round(max(1.5, latency_ms - 0.3), 1)}ms",
        ]

    service_logs: dict[str, Any] = {"lines": log_lines}

    snapshot: dict[str, Any] = {
        "get_service_health": service_health,
        "get_process_memory_history": process_memory,
        "get_gpu_and_power": gpu_and_power,
        "get_jetson_status": jetson_status,
        "get_top_processes": top_processes,
        "get_service_logs_tail": service_logs,
    }

    # Inject probe failure(s) for unresolved scenario or explicit fail_tools override
    tools_to_fail: list[str] = []
    if fail_tools:
        for item in fail_tools:
            if item in N12_CHECK_TO_TOOL:
                tools_to_fail.append(N12_CHECK_TO_TOOL[item])
            elif item in snapshot:
                tools_to_fail.append(item)
    elif scenario == "unresolved":
        raw_targets = target_tools if target_tools is not None else target_tool
        resolved_targets = [
            t for t in parse_expected_tools(raw_targets) if t in snapshot
        ]
        if len(resolved_targets) == 1:
            tools_to_fail = [resolved_targets[0]]
        elif len(resolved_targets) >= 2:
            # Fail exactly 1 target tool so parallel unresolved queries get partial evidence (e.g. ["E001"])
            tools_to_fail = [rng.choice(resolved_targets)]
        else:
            tools_to_fail = list(snapshot.keys())

    for tool_key in dict.fromkeys(tools_to_fail):
        err_choices = _UNAVAILABLE_ERRORS.get(tool_key, (f"{tool_key} is unavailable",))
        snapshot[tool_key] = {"ok": False, "error": rng.choice(err_choices)}

    return snapshot
