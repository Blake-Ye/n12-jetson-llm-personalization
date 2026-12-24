"""Check teacher tool calls, grounding and evidence before accepting a trajectory."""

from __future__ import annotations

import json
import re
from typing import Any

# Keep omitted tool arguments identical to the defaults used by the scorer.
from n12_agent.plan import DEFAULTS
from n12_agent.schemas import RunRecord, validate_diagnosis_evidence

_VALID_OUTCOMES: tuple[str, ...] = ("answered", "replied", "unresolved")

_TOOL_TO_SHORT_NAME: dict[str, str] = {
    "get_service_health": "service_health",
    "get_process_memory_history": "process_memory",
    "get_gpu_and_power": "gpu_and_power",
    "get_jetson_status": "jetson_status",
    "get_top_processes": "top_processes",
    "get_service_logs_tail": "service_logs",
}


def _record_called_tool(
    tool_name: str,
    called_tools: set[str],
    called_checks: set[str],
) -> None:
    called_tools.add(tool_name)
    if tool_name in _TOOL_TO_SHORT_NAME:
        called_checks.add(_TOOL_TO_SHORT_NAME[tool_name])


def _has_invalid_json_tool_call(events: list[dict[str, Any]]) -> bool:
    for event in events:
        if not isinstance(event, dict) or event.get("role") != "assistant":
            continue
        tool_calls = event.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function")
            if not isinstance(fn, dict):
                continue
            args = fn.get("arguments")
            if isinstance(args, str) and "INVALID_JSON" in args:
                return True
    return False


def _find_failed_probes(record: RunRecord) -> list[str]:
    failed: list[str] = []
    obs_eids: set[str] = set()

    for obs in record.observations:
        obs_eids.add(obs.evidence_id)
        if not obs.ok:
            failed.append(f"{obs.tool}({obs.evidence_id})")

    for step in record.path:
        eid = step.get("evidence_id")
        if isinstance(eid, str) and eid in obs_eids:
            continue
        if step.get("ok") is False:
            tool = step.get("tool") or "unknown"
            failed.append(f"{tool}({eid or 'unknown'})")

    return failed


# Separate attempts from successful evidence before checking the teacher’s citations.
def _collect_evidence_and_tools(record: RunRecord) -> tuple[set[str], set[str], set[str]]:
    evidence_status: dict[str, bool] = {}
    called_tools: set[str] = set()
    called_checks: set[str] = set()

    for step in record.path:
        eid = step.get("evidence_id")
        if isinstance(eid, str) and eid:
            evidence_status[eid] = step.get("ok") is True
        tool = step.get("tool")
        if isinstance(tool, str) and tool:
            _record_called_tool(tool, called_tools, called_checks)

    for obs in record.observations:
        evidence_status[obs.evidence_id] = obs.ok
        _record_called_tool(obs.tool, called_tools, called_checks)

    available_evidence_ids = {eid for eid, is_ok in evidence_status.items() if is_ok}
    return available_evidence_ids, called_tools, called_checks


def _parse_allowed_values(raw: str | list[str] | tuple[str, ...] | None) -> set[str] | None:
    if isinstance(raw, str):
        cleaned = raw.strip()
        if cleaned:
            return {part.strip() for part in cleaned.split("|") if part.strip()}
    elif isinstance(raw, (list, tuple, set)):
        cleaned_set = {str(item).strip() for item in raw if str(item).strip()}
        if cleaned_set:
            return cleaned_set
    return None


_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_.])-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![A-Za-z0-9_.])-?\d+(?:\.\d+)?(?![A-Za-z0-9_])")
_EVIDENCE_ID_RE = re.compile(r"\bE\d{2,}\b")
_IDENT_NUM_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_/-]*\d+[A-Za-z0-9_.-]*\b")


def _extract_numbers_from_text(text: str, *, strip_identifiers: bool = False) -> list[tuple[str, float]]:
    cleaned = _EVIDENCE_ID_RE.sub(" ", text)
    if strip_identifiers:
        # Remove version/device identifiers like HTTP/1.1, cpu0, soc0, python3, Qwen3-1.7B,
        # while preserving numbers with units like 25W, 80C, 50ms, 12000KiB, 5s.
        cleaned = re.sub(r"\bHTTP/\d+(?:\.\d+)?\b", " ", cleaned)
        cleaned = re.sub(r"\b[A-Za-z]+[-_/]?\d+(?:\.\d+)?[A-Za-z]*\b", " ", cleaned)
    results: list[tuple[str, float]] = []
    for match in _NUMBER_RE.finditer(cleaned):
        raw = match.group(0)
        try:
            results.append((raw, float(raw.replace(",", ""))))
        except ValueError:
            continue
    return results


# Build the numeric reference set from recorded readings, including nested process and sensor data.
def _collect_observed_numbers(obj: Any, pool: set[float], *, parent_key: str = "") -> None:
    if isinstance(obj, bool) or obj is None:
        return
    if parent_key in ("offsets_s", "sample_interval_s"):
        # Only record the sampling span and sample count, not intermediate tick timestamps
        # (so [0.0, 0.5, 1.0, 1.5, 2.0] never accidentally validates "1 to 2 KiB").
        if isinstance(obj, list) and obj:
            pool.add(float(len(obj)))
            nums = [float(x) for x in obj if isinstance(x, (int, float)) and not isinstance(x, bool)]
            if len(nums) >= 2:
                pool.add(nums[-1] - nums[0])
        return
    if isinstance(obj, (int, float)):
        pool.add(float(obj))
        return
    if isinstance(obj, str):
        for _, val in _extract_numbers_from_text(obj, strip_identifiers=False):
            pool.add(val)
        return
    if isinstance(obj, list):
        pool.add(float(len(obj)))
        numeric_items = [float(x) for x in obj if isinstance(x, (int, float)) and not isinstance(x, bool)]
        if numeric_items:
            pool.add(min(numeric_items))
            pool.add(max(numeric_items))
            pool.add(sum(numeric_items) / len(numeric_items))
            pool.add(numeric_items[-1] - numeric_items[0])
            pool.add(abs(numeric_items[-1] - numeric_items[0]))
        for item in obj:
            _collect_observed_numbers(item, pool)
        return
    if isinstance(obj, dict):
        numeric_vals = [
            float(v)
            for k, v in obj.items()
            if k not in ("offsets_s", "sample_interval_s")
            and isinstance(v, (int, float))
            and not isinstance(v, bool)
        ]
        if numeric_vals:
            pool.add(min(numeric_vals))
            pool.add(max(numeric_vals))
        for k, val in obj.items():
            _collect_observed_numbers(val, pool, parent_key=str(k))


def _expand_unit_conversions(base_numbers: set[float]) -> set[float]:
    expanded = set(base_numbers)
    for v in base_numbers:
        av = abs(v)
        expanded.add(av)
        for factor in (1000.0, 1024.0, 1_000_000.0, 1024.0 * 1024.0):
            expanded.add(v / factor)
            expanded.add(av / factor)
        expanded.add(v * 1000.0)
        expanded.add(v * 1024.0)
    return expanded


# Allow supported unit conversions when comparing claims with observed values.
def _validate_summary_numbers(record: RunRecord) -> tuple[bool, str]:
    """Reject numeric claims in diagnosis.summary unsupported by observations."""
    if record.diagnosis is None or not record.observations:
        return True, "ok"

    base_pool: set[float] = {0.0, 80.0}
    for _, val in _extract_numbers_from_text(record.question, strip_identifiers=False):
        base_pool.add(val)
    for obs in record.observations:
        if not obs.ok:
            continue
        _collect_observed_numbers(obs.arguments, base_pool)
        _collect_observed_numbers(obs.data, base_pool)

    allowed = _expand_unit_conversions(base_pool)
    summary_nums = _extract_numbers_from_text(record.diagnosis.summary, strip_identifiers=True)
    for raw, val in summary_nums:
        if any(abs(val - ref) <= max(0.15, abs(ref) * 0.025) for ref in allowed):
            continue
        return (
            False,
            f"ungrounded numeric claim in summary: {raw!r} not supported by observations",
        )
    return True, "ok"


def _validate_expected_tool_args(
    record: RunRecord,
    expected_tool_args: dict[str, dict[str, Any]],
) -> tuple[bool, str]:
    """Verify that called tools honored explicit argument constraints from the case."""
    calls: list[tuple[str, dict[str, Any]]] = []
    if record.observations:
        for obs in record.observations:
            calls.append((obs.tool, obs.arguments if isinstance(obs.arguments, dict) else {}))
    else:
        for step in record.path:
            tool = step.get("tool")
            args = step.get("arguments")
            if isinstance(tool, str) and tool:
                calls.append((tool, args if isinstance(args, dict) else {}))

    for tool_name, req_args in expected_tool_args.items():
        if not isinstance(req_args, dict) or not req_args:
            continue
        defaults = DEFAULTS.get(tool_name, {})
        matched = False
        observed_for_tool: list[dict[str, Any]] = []

        for called_name, called_args in calls:
            if called_name == tool_name:
                effective = {**defaults, **called_args}
                observed_for_tool.append(effective)
                if all(effective.get(k) == v for k, v in req_args.items()):
                    matched = True
                    break

        if not matched:
            return (
                False,
                f"tool argument mismatch for {tool_name}: expected {req_args!r}, observed {observed_for_tool!r}",
            )
    return True, "ok"


def _call_signature(tool: str, args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    effective = {**DEFAULTS.get(tool, {}), **args}
    return tool, effective


def _sig_sort_key(sig: tuple[str, dict[str, Any]]) -> tuple[str, str]:
    return sig[0], json.dumps(sig[1], sort_keys=True, ensure_ascii=False)


def _normalize_expected_rounds(expected_calls: list[Any]) -> list[list[dict[str, Any]]]:
    """Normalize expected_calls into sequential rounds of 1+ (possibly parallel) calls."""
    if not expected_calls:
        return []
    if any(isinstance(item, list) for item in expected_calls):
        return [item if isinstance(item, list) else [item] for item in expected_calls]
    if any(isinstance(item, dict) and "round" in item for item in expected_calls):
        rounds: list[list[dict[str, Any]]] = []
        last_round: Any = object()
        for item in expected_calls:
            r = item.get("round")
            if r is not None and r == last_round and rounds:
                rounds[-1].append(item)
            else:
                rounds.append([item])
                last_round = r
        return rounds
    return [[call] for call in expected_calls]


# Compare tool names and arguments by round so dependent calls cannot move ahead of their inputs.
def _validate_expected_calls(
    record: RunRecord, expected_calls: list[Any]
) -> tuple[bool, str]:
    if (
        not record.events
        or record.events[-1].get("role") != "assistant"
        or record.events[-1].get("tool_calls")
    ):
        return False, "diagnosis must follow the final tool result"
    expected_rounds = _normalize_expected_rounds(expected_calls)
    expected = [
        sorted(
            (_call_signature(call["tool"], call.get("args") or {}) for call in rnd),
            key=_sig_sort_key,
        )
        for rnd in expected_rounds
    ]
    actual: list[list[tuple[str, dict[str, Any]]]] = []
    for event in record.events:
        tool_calls = event.get("tool_calls")
        if not tool_calls:
            continue
        round_sigs: list[tuple[str, dict[str, Any]]] = []
        for call in tool_calls:
            try:
                parsed_args = json.loads(call["function"]["arguments"])
            except (json.JSONDecodeError, TypeError):
                return False, "invalid tool_call arguments JSON"
            if not isinstance(parsed_args, dict):
                return False, "invalid tool_call arguments JSON"
            round_sigs.append(_call_signature(call["function"]["name"], parsed_args))
        actual.append(sorted(round_sigs, key=_sig_sort_key))
    if actual != expected:
        return False, f"tool call sequence mismatch: expected {expected!r}, got {actual!r}"
    return True, "ok"


# Check coverage as well as validity: a real ID can still omit a required result.
def _find_missing_citations(
    record: RunRecord, expected_calls: list[Any]
) -> list[str]:
    if record.diagnosis is None:
        return []
    cited_ids = set(record.diagnosis.evidence_ids)
    expected_rounds = _normalize_expected_rounds(expected_calls)
    missing: list[str] = []
    obs_idx = 0
    for rnd in expected_rounds:
        rnd_obs = record.observations[obs_idx : obs_idx + len(rnd)]
        obs_idx += len(rnd)
        used: set[int] = set()
        for call in rnd:
            sig = _call_signature(call["tool"], call.get("args") or {})
            matched_obs = None
            for i, obs in enumerate(rnd_obs):
                if i in used:
                    continue
                if _call_signature(obs.tool, obs.arguments) == sig:
                    used.add(i)
                    matched_obs = obs
                    break
            if call.get("cite") and matched_obs is not None and matched_obs.evidence_id not in cited_ids:
                missing.append(matched_obs.evidence_id)
    return missing


# Stop at the first rejection and return its reason to the collection loop.
def validate_distill_record(
    record: RunRecord,
    expected_status: str | list[str] | tuple[str, ...] | None = None,
    required_tools: list[str] | None = None,
    allow_retries: bool = False,
    expected_action_code: str | list[str] | tuple[str, ...] | None = None,
    max_tool_calls: int | None = None,
    expected_tool_args: dict[str, dict[str, Any]] | None = None,
    expected_calls: list[dict[str, Any]] | None = None,
) -> tuple[bool, str]:
    """Validate a teacher RunRecord for distillation quality and grounding."""
    if record.outcome not in _VALID_OUTCOMES:
        return False, f"invalid outcome: {record.outcome!r}"
    if record.failure is not None:
        return False, f"run recorded failure: {record.failure}"
    if record.diagnosis is None:
        return False, "missing diagnosis"

    if not allow_retries:
        if record.retries > 0:
            return False, f"retries not allowed for distillation: retries={record.retries}"
        if _has_invalid_json_tool_call(record.events):
            return False, "assistant tool_call contains INVALID_JSON arguments"

    # Only enforce labels supplied by this case. Some examples constrain the call plan alone.
    allowed_statuses = _parse_allowed_values(expected_status)
    if allowed_statuses is not None and record.diagnosis.status not in allowed_statuses:
        return (
            False,
            f"status mismatch: expected {sorted(allowed_statuses)!r}, got {record.diagnosis.status!r}",
        )

    allowed_actions = _parse_allowed_values(expected_action_code)
    if allowed_actions is not None and record.diagnosis.action_code not in allowed_actions:
        return (
            False,
            f"action_code mismatch: expected {sorted(allowed_actions)!r}, got {record.diagnosis.action_code!r}",
        )

    available_evidence_ids, called_tools, called_checks = _collect_evidence_and_tools(record)
    # Use the largest recorded count so an incomplete path cannot hide excess calls.
    effective_tool_calls = max(record.tool_calls, len(record.observations), len(record.path))
    if max_tool_calls is not None and effective_tool_calls > max_tool_calls:
        return (
            False,
            f"tool_calls exceeded budget: max_tool_calls={max_tool_calls}, got {effective_tool_calls}",
        )
    try:
        validate_diagnosis_evidence(
            diagnosis=record.diagnosis,
            available_evidence_ids=available_evidence_ids,
            tool_calls=effective_tool_calls,
        )
    except ValueError as exc:
        return False, f"invalid evidence_ids: {exc}"

    if record.diagnosis.status != "unresolved":
        failed_probes = _find_failed_probes(record)
        if failed_probes:
            return False, f"failed observation or sub-check with non-unresolved status: {failed_probes}"

    if required_tools:
        missing = [
            req
            for req in required_tools
            if req not in called_tools
            and _TOOL_TO_SHORT_NAME.get(req) not in called_checks
            and req not in called_checks
        ]
        if missing:
            return False, f"missing required tools: {missing}"

    if expected_tool_args:
        ok_args, reason_args = _validate_expected_tool_args(record, expected_tool_args)
        if not ok_args:
            return False, reason_args

    if expected_calls is not None:
        ok_calls, reason_calls = _validate_expected_calls(record, expected_calls)
        if not ok_calls:
            return False, reason_calls
        missing_citations = _find_missing_citations(record, expected_calls)
        if missing_citations:
            return False, f"missing required evidence: {missing_citations}"

    if expected_calls is None or expected_status is not None:
        ok_nums, reason_nums = _validate_summary_numbers(record)
        if not ok_nums:
            return False, reason_nums

    return True, "ok"
