"""Exercise the distillation command without a teacher endpoint."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from n12_agent.prompts import build_system_prompt


def _run_cli(args):
    launcher = Path(__file__).resolve().parents[3] / "n12"
    return subprocess.run([launcher, "distill", *args], capture_output=True, text=True)


def test_cli_distill_with_json_and_jsonl(tmp_path: Path, monkeypatch):
    from teacher_distillation import __main__ as cli_main

    cases = [
        {
            "case_id": "d-001",
            "group_id": "g-001",
            "question": "Check service health.",
            "scenario": "healthy",
            "expected_status": "healthy",
            "required_tools": ["get_service_health"],
        }
    ]
    input_json = tmp_path / "cases.json"
    input_json.write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")
    output_jsonl = tmp_path / "sft.jsonl"

    def fake_teacher(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart("get_service_health", {})])
        return ModelResponse(
            parts=[
                TextPart(
                    json.dumps(
                        {
                            "status": "healthy",
                            "action_code": "none",
                            "evidence_ids": ["E001"],
                            "summary": "Health endpoint returned 200 OK.",
                        },
                        ensure_ascii=False,
                    )
                )
            ]
        )

    monkeypatch.setattr(
        cli_main,
        "build_model",
        lambda *args, **kwargs: (FunctionModel(fake_teacher), "deepseek-v4.1-flash"),
    )

    exit_code = cli_main.main(
        [
            "--backend",
            "deepseek",
            "--input",
            str(input_json),
            "--output",
            str(output_jsonl),
            "--student-model",
            "Qwen3-1.7B",
        ]
    )
    assert exit_code == 0
    rows = [json.loads(line) for line in output_jsonl.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["case_id"] == "d-001"
    assert rows[0]["group_id"] == "g-001"
    assert rows[0]["student_model"] == "Qwen3-1.7B"
    assert rows[0]["messages"][0]["content"] == build_system_prompt("base", "Qwen3-1.7B")


def test_cli_distill_subprocess_jsonl(tmp_path: Path):
    input_jsonl = tmp_path / "cases.jsonl"
    input_jsonl.write_text(
        json.dumps(
            {
                "case_id": "d-test-1",
                "question": "Check service health.",
                "scenario": "healthy",
                "expected_status": "healthy",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    output_jsonl = tmp_path / "out.jsonl"
    proc = _run_cli(
        [
            "--backend",
            "test",
            "--input",
            str(input_jsonl),
            "--output",
            str(output_jsonl),
        ]
    )
    assert proc.returncode == 0, proc.stderr
    stats = json.loads(proc.stdout)
    assert stats["total"] == 1
    assert stats["accepted"] + stats["rejected"] == 1


def test_distillation_requires_input_and_output(tmp_path: Path):
    # Missing --distill-output
    cases_file = tmp_path / "cases.json"
    cases_file.write_text("[]", encoding="utf-8")
    proc_no_out = _run_cli(["--backend", "test", "--distill-input", str(cases_file)])
    assert proc_no_out.returncode == 2

    # Non-existent --distill-input
    proc_missing = _run_cli(
        [
            "--backend",
            "test",
            "--distill-input",
            str(tmp_path / "missing.jsonl"),
            "--distill-output",
            str(tmp_path / "out.jsonl"),
        ]
    )
    assert proc_missing.returncode == 1
