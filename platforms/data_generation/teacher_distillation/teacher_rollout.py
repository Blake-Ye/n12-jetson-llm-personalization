"""Load replay cases, run the teacher and write accepted SFT examples."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

from n12_agent.agent import export_openai_tools_schema, run_diagnostic
from n12_agent.prompts import build_system_prompt
from n12_agent.schemas import SCENARIOS, RunRecord
from n12_agent.telemetry import ReplayTelemetry
from teacher_distillation.validate_trajectory import validate_distill_record


# Accept a JSON object, a list, or one case per line. Reject malformed case containers early.
def load_cases(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Distillation input file not found: {path}")
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        return []

    if path.suffix.lower() not in (".jsonl", ".ndjson"):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
        if parsed is not None:
            if isinstance(parsed, list):
                if not all(isinstance(item, dict) for item in parsed):
                    raise ValueError("JSON case list must contain only objects")
                return parsed
            if isinstance(parsed, dict) and isinstance(parsed.get("cases"), list):
                if not all(isinstance(item, dict) for item in parsed["cases"]):
                    raise ValueError("JSON 'cases' array must contain only objects")
                return parsed["cases"]
            if isinstance(parsed, dict):
                return [parsed]
            raise ValueError("Distillation JSON input must be an object or array of objects")

    cases: list[dict[str, Any]] = []
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        item = json.loads(line)
        if not isinstance(item, dict):
            raise ValueError(f"Line {lineno} in {path} must be a JSON object")
        cases.append(item)
    return cases


def _parse_json_field(value: Any) -> Any:
    if isinstance(value, str):
        stripped = value.strip()
        return json.loads(stripped) if stripped else None
    return value


# Use a supplied snapshot for replay. Only infer a scenario when readings are absent.
def _build_case_telemetry(case: dict[str, Any], expected_status: str | None) -> ReplayTelemetry:
    raw_snapshot = case.get("snapshot")
    if raw_snapshot is None and "snapshot_json" in case:
        raw_snapshot = _parse_json_field(case.get("snapshot_json"))
    elif isinstance(raw_snapshot, str):
        raw_snapshot = _parse_json_field(raw_snapshot)

    scenario = case.get("scenario")
    if not scenario:
        if raw_snapshot is None and expected_status in SCENARIOS:
            scenario = expected_status
        else:
            scenario = "healthy"
    return ReplayTelemetry(scenario=scenario, snapshot=raw_snapshot)


def _extract_required_tools(case: dict[str, Any]) -> list[str] | None:
    raw = case.get("required_tools")
    if raw is None:
        raw = case.get("required_checks")
    if raw is None and "required_checks_json" in case:
        raw = _parse_json_field(case.get("required_checks_json"))
    if isinstance(raw, str):
        raw = _parse_json_field(raw)
    if isinstance(raw, list):
        return [str(item) for item in raw if item]
    return None


# Prefer actual observations; older records may only retain a compact call path.
def _extract_parsed_tools(record: RunRecord) -> list[dict[str, Any]]:
    if record.observations:
        return [
            {
                "name": obs.tool,
                "arguments": copy.deepcopy(obs.arguments),
                "evidence_id": obs.evidence_id,
                "ok": obs.ok,
            }
            for obs in record.observations
        ]

    parsed: list[dict[str, Any]] = []
    for step in record.path:
        tool = step.get("tool")
        if not isinstance(tool, str) or not tool:
            continue
        raw_args = step.get("arguments")
        parsed.append(
            {
                "name": tool,
                "arguments": copy.deepcopy(raw_args) if isinstance(raw_args, dict) else {},
                "evidence_id": step.get("evidence_id"),
                "ok": step.get("ok"),
            }
        )
    return parsed


# Keep tool turns and evidence unchanged when replacing the teacher instructions.
def export_sft_record(
    record: RunRecord,
    student_model_name: str = "Qwen3-1.7B",
    group_id: str | None = None,
    include_tools: bool = False,
) -> dict[str, Any]:
    """Deep-copy trajectory events and compress the leading system prompt to ``base``."""
    messages = copy.deepcopy(record.events)
    short_prompt = build_system_prompt("base", student_model_name)
    if messages and messages[0].get("role") == "system":
        messages[0]["content"] = short_prompt
    else:
        messages.insert(0, {"role": "system", "content": short_prompt})

    exported: dict[str, Any] = {
        "case_id": record.case_id,
        "group_id": group_id if group_id is not None else record.group_id,
        "teacher_model": record.model,
        "student_model": student_model_name,
        "messages": messages,
        "parsed_tools": _extract_parsed_tools(record),
    }
    if include_tools:
        exported["tools"] = export_openai_tools_schema("base", student_model_name)
    return exported


def distill_cases(
    cases: list[dict[str, Any]],
    model: Any,
    model_name: str,
    output_jsonl: Path,
    student_model_name: str = "Qwen3-1.7B",
    backend: str = "deepseek",
) -> dict[str, int]:
    """Run teacher distillation with ``prompt`` profile, validate, and stream SFT JSONL."""
    output_path = Path(output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    accepted = 0
    rejected = 0

    with output_path.open("a", encoding="utf-8") as fh:
        for case in cases:
            question = str(case.get("question") or case.get("user_prompt") or "")
            case_id = case.get("case_id")
            group_id = case.get("group_id")
            expected_status = case.get("expected_status") or case.get("gold_status")
            expected_action_code = case.get("expected_action_code") or case.get("gold_action_code")
            raw_max_calls = case.get("max_tool_calls")
            max_tool_calls = int(raw_max_calls) if raw_max_calls not in (None, "") else None
            raw_tool_args = case.get("expected_tool_args")
            if isinstance(raw_tool_args, str):
                raw_tool_args = _parse_json_field(raw_tool_args)
            expected_tool_args = raw_tool_args if isinstance(raw_tool_args, dict) else None
            case_backend = str(case.get("backend") or backend)

            try:
                required_tools = _extract_required_tools(case)
                telemetry = _build_case_telemetry(case, expected_status)
            except (ValueError, json.JSONDecodeError):
                rejected += 1
                continue

            # The teacher sees the question and can query the snapshot. Expected calls stay with the validator.
            record = run_diagnostic(
                question=question,
                model=model,
                model_name=model_name,
                telemetry=telemetry,
                profile="prompt",
                case_id=case_id,
                backend=case_backend,
                group_id=group_id,
            )
            # Reject inconsistent traces before they become examples for the student.
            ok, reason = validate_distill_record(
                record,
                expected_status=expected_status,
                required_tools=required_tools,
                expected_action_code=expected_action_code,
                max_tool_calls=max_tool_calls,
                expected_tool_args=expected_tool_args,
                expected_calls=case.get("expected_calls"),
            )
            if not ok:
                rejected += 1
                if case.get("expected_calls") is not None:
                    print(f"{case_id}: {reason}", file=sys.stderr)
                continue

            # Flush each accepted example so an interrupted collection keeps completed work.
            sft_record = export_sft_record(
                record,
                student_model_name=student_model_name,
                group_id=group_id,
            )
            fh.write(f"{json.dumps(sft_record, ensure_ascii=False)}\n")
            fh.flush()
            accepted += 1

    return {"total": len(cases), "accepted": accepted, "rejected": rejected}
