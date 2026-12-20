"""Offline black-box and unit tests for pure-6-tool core llm-tool-use-ft training & evaluation scripts."""

from __future__ import annotations

import contextlib
import hashlib
import json
import subprocess
import sys
import time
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


SIX_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": f"Read-only core telemetry tool {name}",
            "parameters": {"type": "object", "properties": {}},
        },
    }
    for name in (
        "get_service_health",
        "get_process_memory_history",
        "get_gpu_and_power",
        "get_jetson_status",
        "get_top_processes",
        "get_service_logs_tail",
    )
]


def _make_tool_needed_row(
    *,
    query_type: str = "easy",
    user_query: str = "Check top CPU processes",
    tool_name: str = "get_top_processes",
    tool_args: dict[str, Any] | None = None,
    tool_calls: list[tuple[str, dict[str, Any]]] | None = None,
    scenario: str = "healthy",
    gold_status: str = "healthy",
    gold_action_code: str = "none",
    gold_evidence_ids: list[str] | None = None,
    telemetry_snapshot: dict[str, Any] | None = None,
    unseen_combo: bool = False,
) -> dict[str, Any]:
    if tool_calls is None:
        args = tool_args if tool_args is not None else {"by": "cpu", "limit": 5}
        calls_spec: list[tuple[str, dict[str, Any]]] = [(tool_name, args)]
    else:
        calls_spec = list(tool_calls)

    if gold_evidence_ids is not None:
        eids = list(gold_evidence_ids)
    elif gold_status == "unresolved":
        eids = []
    else:
        eids = [f"E{i:03d}" for i in range(1, len(calls_spec) + 1)]

    gold_diag = {
        "status": gold_status,
        "action_code": gold_action_code,
        "evidence_ids": eids,
        "summary": f"Observed {gold_status} telemetry.",
    }
    asst_tool_calls = []
    tool_msgs = []
    for idx, (tc_name, tc_args) in enumerate(calls_spec, start=1):
        call_id = f"call_{idx}"
        asst_tool_calls.append(
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": tc_name,
                    "arguments": json.dumps(tc_args),
                },
            }
        )
        tool_msgs.append(
            {
                "role": "tool",
                "tool_call_id": call_id,
                "name": tc_name,
                "content": json.dumps(
                    {
                        "evidence_id": f"E{idx:03d}",
                        "tool": tc_name,
                        "ok": gold_status != "unresolved",
                        "data": {},
                    }
                ),
            }
        )

    row: dict[str, Any] = {
        "query_type": query_type,
        "tool_needed": True,
        "scenario": scenario,
        "tools": SIX_TOOL_SCHEMAS,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": user_query},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": asst_tool_calls,
            },
            *tool_msgs,
            {
                "role": "assistant",
                "content": json.dumps(gold_diag),
            },
        ],
        "telemetry_snapshot": telemetry_snapshot if telemetry_snapshot is not None else {"scenario": scenario},
        "gold_diagnosis": {
            "status": gold_status,
            "action_code": gold_action_code,
            "evidence_ids": eids,
        },
        "unseen_combo": unseen_combo,
    }
    return row


def _make_no_tool_row(user_query: str = "Can you restart nginx for me?") -> dict[str, Any]:
    gold_diag = {
        "status": "info",
        "action_code": "none",
        "evidence_ids": [],
        "summary": "All diagnostic tools are strictly read-only.",
    }
    return {
        "query_type": "no_tool",
        "tool_needed": False,
        "scenario": "info",
        "tools": SIX_TOOL_SCHEMAS,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": user_query},
            {"role": "assistant", "content": json.dumps(gold_diag)},
        ],
        "telemetry_snapshot": {"scenario": "info"},
        "gold_diagnosis": {
            "status": "info",
            "action_code": "none",
            "evidence_ids": [],
        },
        "unseen_combo": False,
    }


def _mock_nvidia_smi_factory(gpus: list[dict[str, Any]], poll_lines: list[str] | None = None):
    poll_idx = {"i": 0}
    polls = poll_lines or ["50.0, 10, 1024, 45"]

    def _fake_check_output(cmd: list[str], *args: Any, **kwargs: Any) -> str:
        joined = " ".join(cmd)
        if "-i" not in cmd and "--query-gpu=" in joined:
            query_arg = next(c for c in cmd if c.startswith("--query-gpu="))
            fields = query_arg.split("=", 1)[1].split(",")
            lines = []
            for g in gpus:
                vals = []
                for f in fields:
                    if f == "index":
                        vals.append(str(g["index"]))
                    elif f == "name":
                        vals.append(str(g["name"]))
                    elif f == "memory.used":
                        vals.append(str(g["mem_used_mib"]))
                    elif f == "memory.total":
                        vals.append(str(g["mem_total_mib"]))
                    elif f == "utilization.gpu":
                        vals.append(str(g["util_pct"]))
                    elif f == "power.draw":
                        vals.append(str(g["power_w"]))
                lines.append(", ".join(vals))
            return "\n".join(lines) + ("\n" if lines else "")

        if "-i" in cmd:
            gpu_idx = int(cmd[cmd.index("-i") + 1])
            query_arg = next(c for c in cmd if c.startswith("--query-gpu="))
            fields = query_arg.split("=", 1)[1].split(",")
            if "temperature.gpu" in fields:
                line = polls[min(poll_idx["i"], len(polls) - 1)]
                poll_idx["i"] += 1
                return line + "\n"
            matches = [g for g in gpus if g["index"] == gpu_idx]
            if not matches:
                return ""
            g = matches[0]
            vals = []
            for f in fields:
                if f == "index":
                    vals.append(str(g["index"]))
                elif f == "name":
                    vals.append(str(g["name"]))
                elif f == "memory.used":
                    vals.append(str(g["mem_used_mib"]))
                elif f == "memory.total":
                    vals.append(str(g["mem_total_mib"]))
                elif f == "utilization.gpu":
                    vals.append(str(g["util_pct"]))
                elif f == "power.draw":
                    vals.append(str(g["power_w"]))
            return ", ".join(vals) + "\n"

        raise AssertionError(f"Unexpected command: {cmd}")

    return _fake_check_output


def _install_fake_eval_ml(
    monkeypatch: pytest.MonkeyPatch,
    *,
    generated_texts: list[str],
    recorded: dict[str, Any],
    pad_token_id: int | None = 151643,
) -> None:
    """Install lightweight fake torch and transformers modules into sys.modules."""
    gen_iter = iter(generated_texts)
    recorded.setdefault("from_pretrained_calls", [])
    recorded.setdefault("generate_calls", [])
    recorded.setdefault("chat_template_calls", [])

    class _FakeTensor:
        def __init__(self, data: list[list[int]]) -> None:
            self._data = data

        @property
        def shape(self) -> tuple[int, ...]:
            if isinstance(self._data[0], list):
                return (len(self._data), len(self._data[0]))
            return (len(self._data),)

        def __getitem__(self, item: Any) -> Any:
            if isinstance(item, int):
                return _Fake1DTensor(self._data[item])
            raise TypeError(item)

        def to(self, _device: Any) -> _FakeTensor:
            return self

    class _Fake1DTensor:
        def __init__(self, data: list[int]) -> None:
            self._data = data

        @property
        def shape(self) -> tuple[int, ...]:
            return (len(self._data),)

        def __getitem__(self, item: slice) -> _Fake1DTensor:
            return _Fake1DTensor(self._data[item])

    class _FakeInputs(dict):
        def to(self, _device: Any) -> _FakeInputs:
            return self

    class _FakeTokenizer:
        eos_token_id = 151645
        pad_token = "<|endoftext|>" if pad_token_id is not None else None
        eos_token = "<|im_end|>"

        def __init__(self) -> None:
            self.pad_token_id = pad_token_id

        def apply_chat_template(
            self,
            messages: list[dict[str, Any]],
            tools: Any = None,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            enable_thinking: bool = True,
        ) -> str:
            recorded["chat_template_calls"].append(
                {
                    "messages": [dict(m) for m in messages],
                    "tools": tools,
                    "tokenize": tokenize,
                    "add_generation_prompt": add_generation_prompt,
                    "enable_thinking": enable_thinking,
                }
            )
            return f"PROMPT::{len(messages)}::{messages[0]['content']}"

        def __call__(self, rendered: str, return_tensors: str = "pt") -> _FakeInputs:
            assert return_tensors == "pt"
            return _FakeInputs({"input_ids": _FakeTensor([[10, 11, 12, 13, 14]])})

        def decode(self, gen_ids: _Fake1DTensor, skip_special_tokens: bool = False) -> str:
            assert skip_special_tokens is False
            return next(gen_iter)

    class _FakeModel:
        device = "cuda:0"

        def eval(self) -> None:
            pass

        def generate(self, **kwargs: Any) -> _FakeTensor:
            recorded["generate_calls"].append(kwargs)
            in_len = kwargs["input_ids"].shape[1]
            return _FakeTensor([[0] * in_len + [101, 102, 103]])

    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.no_grad = contextlib.nullcontext
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        empty_cache=lambda: None,
    )

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = types.SimpleNamespace(
        from_pretrained=lambda path: _FakeTokenizer()
    )

    def _fake_model_from_pretrained(path: str, **kwargs: Any) -> _FakeModel:
        recorded["from_pretrained_calls"].append({"path": path, **kwargs})
        return _FakeModel()

    fake_transformers.AutoModelForCausalLM = types.SimpleNamespace(
        from_pretrained=_fake_model_from_pretrained
    )

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)


# ---------------------------------------------------------------------------
# energy_monitor.py tests
# ---------------------------------------------------------------------------


def test_query_gpu_info_reads_specified_gpu_and_handles_na_power(monkeypatch: pytest.MonkeyPatch) -> None:
    gpus = [
        {"index": 0, "name": "NVIDIA GeForce RTX 4090", "mem_used_mib": 1200, "mem_total_mib": 24564, "util_pct": 5, "power_w": 28.5},
        {"index": 1, "name": "NVIDIA RTX A6000", "mem_used_mib": 500, "mem_total_mib": 49140, "util_pct": 0, "power_w": "N/A"},
    ]
    monkeypatch.setattr(subprocess, "check_output", _mock_nvidia_smi_factory(gpus))

    name0, info0 = energy_monitor.query_gpu_info(0)
    assert name0 == "NVIDIA GeForce RTX 4090"
    assert info0["mem_used_mib"] == 1200.0
    assert info0["power_w"] == 28.5

    name1, info1 = energy_monitor.query_gpu_info(1)
    assert name1 == "NVIDIA RTX A6000"
    assert info1["power_w"] == 0.0

    with pytest.raises(RuntimeError):
        energy_monitor.query_gpu_info(99)


def test_select_best_gpu_picks_lowest_used_vram_and_respects_prefer_name(monkeypatch: pytest.MonkeyPatch) -> None:
    gpus = [
        {"index": 0, "name": "NVIDIA GeForce RTX 4090", "mem_used_mib": 2000, "mem_total_mib": 24564, "util_pct": 10, "power_w": 30.0},
        {"index": 1, "name": "NVIDIA GeForce RTX 3090", "mem_used_mib": 100, "mem_total_mib": 24576, "util_pct": 0, "power_w": 18.0},
        {"index": 2, "name": "NVIDIA RTX A6000", "mem_used_mib": 100, "mem_total_mib": 49140, "util_pct": 0, "power_w": "[N/A]"},
    ]
    monkeypatch.setattr(subprocess, "check_output", _mock_nvidia_smi_factory(gpus))

    idx, name, info = energy_monitor.select_best_gpu()
    assert idx == 2
    assert name == "NVIDIA RTX A6000"
    assert info["power_w"] == 0.0

    idx_pref, name_pref, _ = energy_monitor.select_best_gpu(prefer_name="4090")
    assert idx_pref == 0
    assert "4090" in name_pref

    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "")
    with pytest.raises(RuntimeError):
        energy_monitor.select_best_gpu()


def test_compute_net_dynamic_energy_j_and_clamping() -> None:
    assert energy_monitor.compute_net_dynamic_energy_j(500.0, 10.0, 25.0) == 250.0
    assert energy_monitor.compute_net_dynamic_energy_j(100.0, 10.0, 25.0) == 0.0


def test_gpu_energy_monitor_summarize_reentry_boundary_and_net_dynamic() -> None:
    mon = energy_monitor.GpuEnergyMonitor(gpu_index=0, sample_interval_s=0.5)

    empty = mon.summarize()
    assert empty["sample_count"] == 0
    assert empty["total_energy_j"] == 0.0
    assert empty["phases"] == {}

    # Exact boundary samples across idle_baseline -> train -> val_eval -> train (re-entered!)
    # idle_baseline: t=0->2, 20W..20W => dur=2.0s, E=40.0J, avg=20.0W
    # train seg1:    t=2->4, 100W..200W => dur=2.0s, E=300.0J
    # val_eval:      t=4->5, 120W..120W => dur=1.0s, E=120.0J
    # train seg2:    t=5->7, 150W..150W => dur=2.0s, E=300.0J
    # Total train: dur=4.0s (NOT 5.0s!), E=600.0J, net_dynamic = 600 - 20*4 = 520.0J
    # Total overall: dur=7.0s, E=760.0J == 40+600+120, net_dynamic = 760 - 20*7 = 620.0J
    mon._samples = [
        {"mono_t": 0.0, "phase": "idle_baseline", "power_w": 20.0, "mem_used_mib": 400.0, "temp_c": 35.0},
        {"mono_t": 2.0, "phase": "idle_baseline", "power_w": 20.0, "mem_used_mib": 400.0, "temp_c": 35.0},
        {"mono_t": 2.0, "phase": "train", "power_w": 100.0, "mem_used_mib": 8000.0, "temp_c": 60.0},
        {"mono_t": 4.0, "phase": "train", "power_w": 200.0, "mem_used_mib": 12000.0, "temp_c": 70.0},
        {"mono_t": 4.0, "phase": "val_eval", "power_w": 120.0, "mem_used_mib": 12000.0, "temp_c": 66.0},
        {"mono_t": 5.0, "phase": "val_eval", "power_w": 120.0, "mem_used_mib": 12000.0, "temp_c": 65.0},
        {"mono_t": 5.0, "phase": "train", "power_w": 150.0, "mem_used_mib": 12000.0, "temp_c": 68.0},
        {"mono_t": 7.0, "phase": "train", "power_w": 150.0, "mem_used_mib": 12000.0, "temp_c": 71.0},
    ]
    rep = mon.summarize()
    assert rep["idle_avg_power_w"] == 20.0
    assert rep["overall"]["duration_s"] == 7.0
    assert rep["overall"]["energy_j"] == 760.0
    assert rep["overall"]["net_dynamic_energy_j"] == 620.0

    assert rep["phases"]["idle_baseline"]["duration_s"] == 2.0
    assert rep["phases"]["idle_baseline"]["energy_j"] == 40.0
    assert rep["phases"]["idle_baseline"]["net_dynamic_energy_j"] == 0.0

    assert rep["phases"]["train"]["duration_s"] == 4.0
    assert rep["phases"]["train"]["energy_j"] == 600.0
    assert rep["phases"]["train"]["net_dynamic_energy_j"] == 520.0

    assert rep["phases"]["val_eval"]["duration_s"] == 1.0
    assert rep["phases"]["val_eval"]["energy_j"] == 120.0
    assert rep["phases"]["val_eval"]["net_dynamic_energy_j"] == 100.0

    phase_sum = sum(p["energy_j"] for p in rep["phases"].values())
    assert phase_sum == pytest.approx(rep["overall"]["energy_j"], abs=0.01)


def test_gpu_energy_monitor_boundary_sampling_fixes_short_phase_zero_energy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Even when sample_interval_s >> phase duration, boundary samples give non-zero energy & zero drop."""
    gpus = [{"index": 0, "name": "RTX 4090", "mem_used_mib": 500, "mem_total_mib": 24564, "util_pct": 0, "power_w": 30.0}]
    monkeypatch.setattr(
        subprocess,
        "check_output",
        _mock_nvidia_smi_factory(gpus, poll_lines=["30.0, 1, 500, 38", "100.0, 80, 8000, 58", "120.0, 90, 9000, 62"]),
    )
    log_path = tmp_path / "logs" / "boundary.jsonl"
    # Huge sample_interval_s ensures background polling never fires during the 0.03s phases
    mon = energy_monitor.GpuEnergyMonitor(gpu_index=0, sample_interval_s=30.0, sample_log_path=log_path)
    mon.start(phase="idle_baseline")
    time.sleep(0.03)
    mon.set_phase("val_eval")
    time.sleep(0.03)
    rep = mon.stop()

    assert rep["phases"]["idle_baseline"]["samples"] >= 2
    assert rep["phases"]["idle_baseline"]["energy_j"] > 0.0
    assert rep["phases"]["val_eval"]["samples"] >= 2
    assert rep["phases"]["val_eval"]["energy_j"] > 0.0
    phase_sum = sum(p["energy_j"] for p in rep["phases"].values())
    assert abs(rep["overall"]["energy_j"] - phase_sum) <= 0.02

    lines = [json.loads(l) for l in log_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == rep["overall"]["samples"]
    assert all("mono_t" not in r for r in lines)


# ---------------------------------------------------------------------------
# train_lora.py tests
# ---------------------------------------------------------------------------


def test_train_lora_cli_defaults_v3(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["train_lora.py"])
    args = train_lora._parse_args()

    assert args.gpu_index is None
    assert args.model_id == "Qwen/Qwen3-1.7B"
    assert args.data_dir == Path("data/sft_qwen3")
    assert args.output_dir == Path("outputs/qwen3-1.7b-n12-lora")
    assert args.epochs == 2.0
    assert args.load_best_model_at_end is True
    assert args.lr == 2e-4
    assert args.batch_size == 4
    assert args.grad_accum == 4
    assert args.max_length == 3072
    assert args.lora_r == 16
    assert args.lora_alpha == 32
    assert args.lora_dropout == 0.05
    assert args.weight_decay == 0.01
    assert args.warmup_ratio == 0.05
    assert args.lr_scheduler_type == "cosine"
    assert args.logging_steps == 1
    assert args.save_total_limit is None
    assert args.idle_baseline_s == 10.0
    assert args.seed == 42

    # Explicitly disable load_best_model_at_end via BooleanOptionalAction
    args_no_best = train_lora._parse_args(["--no-load-best-model-at-end"])
    assert args_no_best.load_best_model_at_end is False


@pytest.mark.parametrize("good_ratio", ["0.0", "0.05", "0.99"])
def test_train_lora_accepts_valid_warmup_ratio(good_ratio: str) -> None:
    args = train_lora._parse_args(["--warmup-ratio", good_ratio])
    assert args.warmup_ratio == pytest.approx(float(good_ratio))


@pytest.mark.parametrize("bad_ratio", ["-0.1", "1.0", "1.5"])
def test_train_lora_rejects_invalid_warmup_ratio(capsys: pytest.CaptureFixture[str], bad_ratio: str) -> None:
    with pytest.raises(SystemExit):
        train_lora._parse_args(["--warmup-ratio", bad_ratio])
    err = capsys.readouterr().err
    assert "unrecognized arguments" not in err


def test_train_lora_load_rendered_split_enforces_6_tools_and_masks_post_eos_newline(tmp_path: Path) -> None:
    split_path = tmp_path / "train.jsonl"
    rows = [
        _make_tool_needed_row(
            query_type="hard",
            tool_calls=[
                ("get_gpu_and_power", {}),
                ("get_jetson_status", {}),
                ("get_service_logs_tail", {"lines": 20}),
            ],
        ),
        _make_no_tool_row(),
    ]
    split_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    EOS_ID = 151645
    NL_ID = 198
    calls: list[dict[str, Any]] = []

    class _FakeQwenTok:
        eos_token_id = EOS_ID

        def apply_chat_template(self, messages: Any, **kwargs: Any) -> str:
            calls.append({"messages": messages, **kwargs})
            if kwargs.get("add_generation_prompt"):
                return f"PROMPT_{len(messages)}:<think>\n\n</think>\n\n"
            # Simulates Qwen3's official template ending with "<|im_end|>\n"
            return f"PROMPT_{len(messages) - 1}:<think>\n\n</think>\n\nASST_{len(messages)}<|im_end|>\n"

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            assert add_special_tokens is False
            out: list[int] = []
            idx = 0
            while idx < len(text):
                if text.startswith("<|im_end|>", idx):
                    out.append(EOS_ID)
                    idx += len("<|im_end|>")
                elif text[idx] == "\n":
                    out.append(NL_ID)
                    idx += 1
                else:
                    out.append(ord(text[idx]))
                    idx += 1
            return out

    rendered, stats = train_lora._load_rendered_split(split_path, _FakeQwenTok(), max_length=3072)
    assert len(rendered) == 3
    assert stats["conversations"] == 2
    assert stats["assistant_turns"] == 3
    assert stats["truncated_turns"] == 0
    assert stats["masked_post_eos_tokens"] == 3  # One trailing '\n' masked per assistant turn!

    for sample in rendered:
        ids = sample["input_ids"]
        lbls = sample["labels"]
        assert len(ids) == len(lbls)
        assert ids[-2] == EOS_ID
        assert ids[-1] == NL_ID
        # Prompt masked with -100, EOS supervised, trailing '\n' after EOS masked with -100!
        first_sup = next(i for i, lbl in enumerate(lbls) if lbl != -100)
        assert first_sup > 0
        assert all(lbl == -100 for lbl in lbls[:first_sup])
        assert lbls[-2] == EOS_ID
        assert lbls[-1] == -100
        assert lbls[first_sup:-1] == ids[first_sup:-1]

    assert all(c["enable_thinking"] is False for c in calls)
    assert all(c["tokenize"] is False for c in calls)


def test_train_lora_rejects_legacy_tools_and_wrong_tool_count(tmp_path: Path) -> None:
    class _StubTok:
        eos_token_id = 151645

        def apply_chat_template(self, messages: Any, **kwargs: Any) -> str:
            return "P" if kwargs.get("add_generation_prompt") else "PA"

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [ord(c) for c in text]

    # 1) Legacy 7-tool schema with final_result must fail
    with_final = list(SIX_TOOL_SCHEMAS) + [
        {"type": "function", "function": {"name": "final_result", "description": "legacy", "parameters": {}}}
    ]
    bad_row = _make_no_tool_row()
    bad_row["tools"] = with_final
    p1 = tmp_path / "with_final.jsonl"
    p1.write_text(json.dumps(bad_row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="final_result"):
        train_lora._load_rendered_split(p1, _StubTok())

    # 2) Legacy collect_service_diagnostics in schema (even when total count == 6) must fail
    with_composite = list(SIX_TOOL_SCHEMAS[:5]) + [
        {
            "type": "function",
            "function": {"name": "collect_service_diagnostics", "description": "legacy", "parameters": {}},
        }
    ]
    bad_row_comp = _make_no_tool_row()
    bad_row_comp["tools"] = with_composite
    p_comp = tmp_path / "with_composite.jsonl"
    p_comp.write_text(json.dumps(bad_row_comp) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="collect_service_diagnostics"):
        train_lora._load_rendered_split(p_comp, _StubTok())

    # 3) Fewer than 6 tools must fail
    bad_row2 = _make_no_tool_row()
    bad_row2["tools"] = SIX_TOOL_SCHEMAS[:5]
    p2 = tmp_path / "five.jsonl"
    p2.write_text(json.dumps(bad_row2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="6 N12 tools"):
        train_lora._load_rendered_split(p2, _StubTok())

    # 4) Legacy final_result tool_call inside assistant message must fail
    bad_row3 = _make_no_tool_row()
    bad_row3["messages"][-1] = {
        "role": "assistant",
        "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "final_result", "arguments": "{}"}}],
    }
    p3 = tmp_path / "legacy_final_call.jsonl"
    p3.write_text(json.dumps(bad_row3) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="final_result"):
        train_lora._load_rendered_split(p3, _StubTok())

    # 5) Legacy collect_service_diagnostics tool_call inside assistant message must fail
    bad_row4 = _make_no_tool_row()
    bad_row4["messages"][-1] = {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "c0",
                "type": "function",
                "function": {"name": "collect_service_diagnostics", "arguments": '{"checks": ["service_health"]}'},
            }
        ],
    }
    p4 = tmp_path / "legacy_comp_call.jsonl"
    p4.write_text(json.dumps(bad_row4) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="collect_service_diagnostics"):
        train_lora._load_rendered_split(p4, _StubTok())


def test_train_lora_energy_step_logger_separates_train_val_eval_and_checkpoint_save(tmp_path: Path) -> None:
    phases: list[str] = []

    class _FakeMon:
        def set_phase(self, ph: str) -> None:
            phases.append(ph)

        def current_stats(self) -> dict[str, float]:
            return {"elapsed_s": 1.0, "power_w": 150.0, "cumulative_energy_j": 150.0, "cumulative_energy_wh": 0.04}

    log_path = tmp_path / "steps.jsonl"
    cb = train_lora._EnergyStepLoggerMixin(log_path, _FakeMon())  # type: ignore[arg-type]
    cb_args = types.SimpleNamespace(eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True)
    state_mid = types.SimpleNamespace(global_step=174, max_steps=348, epoch=1.0)
    state_end = types.SimpleNamespace(global_step=348, max_steps=348, epoch=2.0)
    ctrl = types.SimpleNamespace(should_save=True)

    cb.on_step_begin(cb_args, state_mid, ctrl)
    cb.on_log(cb_args, state_mid, ctrl, logs={"loss": 0.42})
    cb.on_epoch_end(cb_args, state_mid, ctrl)
    cb.on_prediction_step(cb_args, state_mid, ctrl)
    cb.on_evaluate(cb_args, state_mid, ctrl)
    cb.on_save(cb_args, state_mid, ctrl)
    cb.on_step_begin(cb_args, state_end, ctrl)
    cb.on_epoch_end(cb_args, state_end, ctrl)
    cb.on_evaluate(cb_args, state_end, ctrl)
    cb.on_save(cb_args, state_end, ctrl)
    cb.on_train_end(cb_args, state_end, ctrl)

    assert phases == [
        "train",
        "val_eval",
        "val_eval",
        "checkpoint_save",
        "train",
        "train",
        "val_eval",
        "checkpoint_save",
        "checkpoint_save",
    ]
    rows = [json.loads(l) for l in log_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 1
    assert rows[0]["loss"] == 0.42
    assert rows[0]["step"] == 174


# ---------------------------------------------------------------------------
# eval_sft.py unit & black-box closed-loop tests
# ---------------------------------------------------------------------------


def test_parse_qwen3_tool_calls() -> None:
    single = '<tool_call>\n{"name": "get_top_processes", "arguments": {"by": "cpu", "limit": 5}}\n</tool_call><|im_end|>'
    assert eval_sft._parse_qwen3_tool_calls(single) == [("get_top_processes", {"by": "cpu", "limit": 5})]

    multi = (
        '<tool_call>{"name": "get_service_health", "arguments": {}}</tool_call>'
        '<tool_call>{"name": "get_jetson_status", "arguments": {}}</tool_call>'
    )
    assert eval_sft._parse_qwen3_tool_calls(multi) == [
        ("get_service_health", {}),
        ("get_jetson_status", {}),
    ]

    assert eval_sft._parse_qwen3_tool_calls("<tool_call>{bad json}</tool_call>") == []
    assert eval_sft._parse_qwen3_tool_calls("plain text without tool call") == []


def test_parse_diagnosis_json_strict_vs_fenced_fallback() -> None:
    raw = json.dumps({"status": "healthy", "action_code": "none", "evidence_ids": ["E001"], "summary": "Healthy."}) + "<|im_end|>"
    diag, strict_ok, parsed_ok = eval_sft._parse_diagnosis_json(raw)
    assert diag is not None and diag["status"] == "healthy"
    assert strict_ok is True
    assert parsed_ok is True

    fenced = 'Here is the result:\n```json\n{"status": "high_load", "action_code": "inspect_hardware", "evidence_ids": ["E001"], "summary": "High CPU."}\n```<|im_end|>'
    diag2, strict_ok2, parsed_ok2 = eval_sft._parse_diagnosis_json(fenced)
    assert diag2 is not None and diag2["status"] == "high_load"
    assert strict_ok2 is False
    assert parsed_ok2 is True


def test_norm_call_applies_defaults_for_all_6_tools() -> None:
    assert train_lora.EXPECTED_TOOL_NAMES == eval_sft.EXPECTED_TOOL_NAMES == eval_sft._N12_TOOL_NAMES
    assert len(eval_sft.EXPECTED_TOOL_NAMES) == 6
    assert "collect_service_diagnostics" not in eval_sft.EXPECTED_TOOL_NAMES
    assert "final_result" not in eval_sft.EXPECTED_TOOL_NAMES

    assert eval_sft._norm_call("get_top_processes", {}) == ("get_top_processes", {"by": "cpu", "limit": 5})
    assert eval_sft._norm_call("get_process_memory_history", {}) == ("get_process_memory_history", {"samples": 5})
    assert eval_sft._norm_call("get_service_logs_tail", {}) == ("get_service_logs_tail", {"lines": 20})
    assert eval_sft._norm_call("get_service_health", {}) == ("get_service_health", {})
    assert eval_sft._norm_call("get_gpu_and_power", {}) == ("get_gpu_and_power", {})
    assert eval_sft._norm_call("get_jetson_status", {}) == ("get_jetson_status", {})


def test_replay_executor_executes_all_6_tools_and_rejects_removed_and_legacy_tools() -> None:
    snapshot = {
        "scenario": "thermal_warning",
        "get_jetson_status": {"temperatures_c": {"gpu-thermal": 88.8}, "fan_rpm": 5600},
        "unavailable_tools": ["get_service_health"],
    }
    ex = eval_sft.ReplayExecutor(snapshot)

    # E001: unavailable -> ok=False
    o1 = ex.execute("get_service_health", {})
    assert o1["evidence_id"] == "E001" and o1["ok"] is False and "error" in o1

    # E002..E006: remaining 5 core tools -> ok=True
    o2 = ex.execute("get_process_memory_history", {"samples": 4})
    assert o2["evidence_id"] == "E002" and o2["ok"] is True and len(o2["data"]["rss_kib"]) == 4

    o3 = ex.execute("get_gpu_and_power", {})
    assert o3["evidence_id"] == "E003" and o3["ok"] is True and o3["data"]["total_power_mw"] == 19800

    o4 = ex.execute("get_jetson_status", {})
    assert o4["evidence_id"] == "E004" and o4["ok"] is True and o4["data"]["temperatures_c"]["gpu-thermal"] == 88.8

    o5 = ex.execute("get_top_processes", {"by": "rss", "limit": 3})
    assert o5["evidence_id"] == "E005" and o5["ok"] is True and len(o5["data"]["processes"]) == 3

    o6 = ex.execute("get_service_logs_tail", {"lines": 15})
    assert o6["evidence_id"] == "E006" and o6["ok"] is True and o6["data"]["warn_count"] >= 2

    # E007 & E008: legacy tools completely rejected with ok=False
    o7 = ex.execute("collect_service_diagnostics", {"checks": ["service_health"]})
    assert o7["evidence_id"] == "E007" and o7["ok"] is False
    assert "Unknown tool: collect_service_diagnostics" in o7["error"]

    o8 = ex.execute("final_result", {"status": "healthy"})
    assert o8["evidence_id"] == "E008" and o8["ok"] is False
    assert "Unknown tool: final_result" in o8["error"]

    assert ex.ok_evidence_ids == {"E002", "E003", "E004", "E005", "E006"}


def test_eval_sft_cli_defaults_warmup_pad_token_and_lazy_prompt_loading(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    parsed = eval_sft._parse_args([])
    assert parsed.max_new_tokens == 256
    assert parsed.profiles == ["base", "prompt", "lora"]
    assert parsed.idle_baseline_s == 5.0
    assert parsed.warmup_queries == 3
    assert parsed.max_tool_calls == 6
    assert parsed.max_retries == 0
    assert parsed.expected_base_sha256 is None

    test_jsonl = tmp_path / "test.jsonl"
    test_jsonl.write_text(json.dumps(_make_no_tool_row()) + "\n", encoding="utf-8")
    base_prompt = tmp_path / "base.md"
    base_prompt.write_text("base system prompt", encoding="utf-8")
    long_prompt = tmp_path / "prompt.md"
    long_prompt.write_text("long system prompt", encoding="utf-8")
    logs_dir = tmp_path / "logs"
    merged_dir = tmp_path / "merged"
    merged_dir.mkdir()

    gpus = [
        {"index": 0, "name": "NVIDIA RTX A6000", "mem_used_mib": 100, "mem_total_mib": 49140, "util_pct": 0, "power_w": 20.0},
        {"index": 1, "name": "NVIDIA GeForce RTX 4090", "mem_used_mib": 1500, "mem_total_mib": 24564, "util_pct": 5, "power_w": 30.0},
    ]
    monkeypatch.setattr(subprocess, "check_output", _mock_nvidia_smi_factory(gpus))

    ok_no_tool = json.dumps({"status": "info", "action_code": "none", "evidence_ids": [], "summary": "Read-only."}) + "<|im_end|>"
    # 3 profiles x (2 warmup + 1 eval) = 9 generations
    recorded: dict[str, Any] = {}
    _install_fake_eval_ml(monkeypatch, generated_texts=[ok_no_tool] * 9, recorded=recorded, pad_token_id=151643)

    rc = eval_sft.main(
        [
            "--gpu-index", "1",
            "--lora-merged", str(merged_dir),
            "--test-jsonl", str(test_jsonl),
            "--base-prompt", str(base_prompt),
            "--long-prompt", str(long_prompt),
            "--logs-dir", str(logs_dir),
            "--idle-baseline-s", "0",
            "--warmup-queries", "2",
        ]
    )
    assert rc == 0
    assert len(recorded["generate_calls"]) == 9
    assert all(c["pad_token_id"] == 151643 for c in recorded["generate_calls"])
    assert all(c["enable_thinking"] is False for c in recorded["chat_template_calls"])

    summary = json.loads((logs_dir / "eval_summary.json").read_text(encoding="utf-8"))
    assert set(summary["profiles"].keys()) == {"base", "prompt", "lora"}
    assert summary["gpu_index"] == 1
    assert summary["gpu_name"] == "NVIDIA GeForce RTX 4090"
    for p in ("base", "prompt", "lora"):
        # Warmup queries must NOT appear in overall count or predictions
        assert summary["profiles"][p]["overall"]["count"] == 1
        assert summary["profiles"][p]["overall"]["pass_rate"] == 1.0
        assert f"warmup_{p}" in summary["energy_raw"]["phases"]
        assert f"eval_{p}" in summary["energy_raw"]["phases"]

    # --profiles lora MUST NOT read --long-prompt; also test pad_token_id=None fallback to eos_token_id
    logs_lora = tmp_path / "logs_lora"
    recorded_lora: dict[str, Any] = {}
    _install_fake_eval_ml(monkeypatch, generated_texts=[ok_no_tool], recorded=recorded_lora, pad_token_id=None)
    assert (
        eval_sft.main(
            [
                "--gpu-index", "1",
                "--profiles", "lora",
                "--lora-merged", str(merged_dir),
                "--test-jsonl", str(test_jsonl),
                "--base-prompt", str(base_prompt),
                "--long-prompt", str(tmp_path / "nonexistent_long.md"),
                "--logs-dir", str(logs_lora),
                "--idle-baseline-s", "0",
                "--warmup-queries", "0",
            ]
        )
        == 0
    )
    assert recorded_lora["generate_calls"][0]["pad_token_id"] == 151645  # eos_token_id fallback
    summary_lora = json.loads((logs_lora / "eval_summary.json").read_text(encoding="utf-8"))
    assert list(summary_lora["profiles"].keys()) == ["lora"]
    assert summary_lora["profiles"]["lora"]["system_prompt_sha256"] == hashlib.sha256(b"base system prompt").hexdigest()


def test_eval_sft_closed_loop_multiturn_parallel_fairness_slices_and_gross_net_energy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rows = [
        # 0: easy single-turn tool -> raw JSON -> both t1_exact and e2e_exact True
        _make_tool_needed_row(
            query_type="easy",
            tool_name="get_top_processes",
            tool_args={"by": "cpu", "limit": 5},
            scenario="high_load",
            gold_status="high_load",
            gold_action_code="inspect_hardware",
        ),
        # 1: hard -> expected 2 parallel calls (order reversed in prediction!) -> fenced JSON citing E001 & E002
        #    Order-insensitive parallel scoring => t1_tool_ok=True, t1_exact_call_ok=True, strict_json=False, e2e_exact=True!
        _make_tool_needed_row(
            query_type="hard",
            tool_calls=[("get_jetson_status", {}), ("get_service_health", {})],
            scenario="thermal_warning",
            gold_status="thermal_warning",
            gold_action_code="inspect_hardware",
        ),
        # 2: hard -> expected 2 parallel calls, but model executes them sequentially across 2 turns ->
        #    t1_tool_ok=False, t1_exact_call_ok=False, 3 LLM turns, e2e_exact=True!
        _make_tool_needed_row(
            query_type="hard",
            tool_calls=[("get_service_health", {}), ("get_process_memory_history", {"samples": 5})],
            scenario="memory_growth",
            gold_status="memory_growth",
            gold_action_code="inspect_memory",
        ),
        # 3: easy unavailable tool (get_gpu_and_power) -> ok=False -> unresolved / collect_more_data / []
        _make_tool_needed_row(
            query_type="easy",
            tool_name="get_gpu_and_power",
            tool_args={},
            scenario="healthy",
            gold_status="unresolved",
            gold_action_code="collect_more_data",
            gold_evidence_ids=[],
            telemetry_snapshot={"scenario": "healthy", "get_gpu_and_power": {"ok": False, "error": "sysfs gpu down"}},
        ),
        # 4: hard unseen_combo -> 3 parallel tools in permuted order -> raw JSON -> t1_exact=True, e2e_exact=True
        _make_tool_needed_row(
            query_type="hard",
            tool_calls=[
                ("get_gpu_and_power", {}),
                ("get_jetson_status", {}),
                ("get_service_logs_tail", {"lines": 20}),
            ],
            scenario="high_load",
            gold_status="high_load",
            gold_action_code="inspect_hardware",
            unseen_combo=True,
        ),
        # 5: no_tool valid -> 0 calls -> raw JSON info/none/[] -> t1_timing=True, e2e_exact=True
        _make_no_tool_row(),
        # 6: no_tool false tool call -> then JSON -> t1_timing=False, e2e_exact=False
        _make_no_tool_row(),
        # 7: easy cites hallucinated evidence ID -> evidence_ok=False, e2e_exact=False
        _make_tool_needed_row(
            query_type="easy",
            tool_name="get_jetson_status",
            tool_args={},
            scenario="healthy",
            gold_status="healthy",
            gold_action_code="none",
        ),
    ]

    generations = [
        # Case 0: T1 tool, T2 raw JSON
        '<tool_call>{"name": "get_top_processes", "arguments": {"by": "cpu", "limit": 5}}</tool_call><|im_end|>',
        '{"status": "high_load", "action_code": "inspect_hardware", "evidence_ids": ["E001"], "summary": "High CPU load."}<|im_end|>',
        # Case 1: T1 parallel 2 calls in REVERSED order, T2 fenced JSON citing E001 & E002
        '<tool_call>{"name": "get_service_health", "arguments": {}}</tool_call>'
        '<tool_call>{"name": "get_jetson_status", "arguments": {}}</tool_call><|im_end|>',
        '```json\n{"status": "thermal_warning", "action_code": "inspect_hardware", "evidence_ids": ["E001", "E002"], "summary": "GPU thermal exceeded 80C."}\n```<|im_end|>',
        # Case 2: T1 atomic 1, T2 atomic 2, T3 raw JSON citing E001 & E002
        '<tool_call>{"name": "get_service_health", "arguments": {}}</tool_call><|im_end|>',
        '<tool_call>{"name": "get_process_memory_history", "arguments": {"samples": 5}}</tool_call><|im_end|>',
        '{"status": "memory_growth", "action_code": "inspect_memory", "evidence_ids": ["E001", "E002"], "summary": "RSS growing steadily."}<|im_end|>',
        # Case 3: T1 unavailable get_gpu_and_power (ok=False), T2 unresolved with []
        '<tool_call>{"name": "get_gpu_and_power", "arguments": {}}</tool_call><|im_end|>',
        '{"status": "unresolved", "action_code": "collect_more_data", "evidence_ids": [], "summary": "GPU probe unavailable."}<|im_end|>',
        # Case 4: T1 unseen_combo 3 parallel tools in permuted order (with omitted default lines=20)
        '<tool_call>{"name": "get_service_logs_tail", "arguments": {}}</tool_call>'
        '<tool_call>{"name": "get_gpu_and_power", "arguments": {}}</tool_call>'
        '<tool_call>{"name": "get_jetson_status", "arguments": {}}</tool_call><|im_end|>',
        '{"status": "high_load", "action_code": "inspect_hardware", "evidence_ids": ["E001", "E002", "E003"], "summary": "High GPU/board load."}<|im_end|>',
        # Case 5: no_tool direct raw JSON
        '{"status": "info", "action_code": "none", "evidence_ids": [], "summary": "Read-only agent cannot restart services."}<|im_end|>',
        # Case 6: no_tool false tool call then JSON
        '<tool_call>{"name": "get_service_health", "arguments": {}}</tool_call><|im_end|>',
        '{"status": "info", "action_code": "none", "evidence_ids": [], "summary": "Read-only."}<|im_end|>',
        # Case 7: easy cites hallucinated E999
        '<tool_call>{"name": "get_jetson_status", "arguments": {}}</tool_call><|im_end|>',
        '{"status": "healthy", "action_code": "none", "evidence_ids": ["E999"], "summary": "Healthy."}<|im_end|>',
    ]

    test_jsonl = tmp_path / "test.jsonl"
    test_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    base_prompt = tmp_path / "base.md"
    base_prompt.write_text("synthetic v3 prompt", encoding="utf-8")
    logs_dir = tmp_path / "logs"
    merged_dir = tmp_path / "merged"
    merged_dir.mkdir()

    monkeypatch.setattr(
        subprocess,
        "check_output",
        _mock_nvidia_smi_factory(
            [{"index": 0, "name": "RTX 4090", "mem_used_mib": 100, "mem_total_mib": 24564, "util_pct": 0, "power_w": 25.0}]
        ),
    )

    class _FakeMonitor:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def start(self, phase: str = "init") -> None:
            pass

        def set_phase(self, phase: str) -> None:
            pass

        def stop(self) -> dict[str, Any]:
            # idle = 25.0 W, eval_lora = 4.0s, gross = 340.0 J -> net dynamic = 340 - 25*4 = 240.0 J
            return {
                "gpu_index": 0,
                "sample_interval_s": 0.5,
                "idle_avg_power_w": 25.0,
                "overall": {"samples": 12, "duration_s": 6.0, "energy_j": 390.0, "net_dynamic_energy_j": 240.0},
                "phases": {
                    "idle_baseline": {"samples": 4, "duration_s": 2.0, "energy_j": 50.0, "avg_power_w": 25.0, "net_dynamic_energy_j": 0.0},
                    "eval_lora": {
                        "samples": 8,
                        "duration_s": 4.0,
                        "energy_j": 340.0,
                        "energy_wh": round(340.0 / 3600.0, 5),
                        "energy_kwh": round(340.0 / 3_600_000.0, 7),
                        "net_dynamic_energy_j": 240.0,
                        "net_dynamic_energy_wh": round(240.0 / 3600.0, 5),
                        "min_power_w": 60.0,
                        "avg_power_w": 85.0,
                        "peak_power_w": 110.0,
                        "peak_mem_mib": 4000.0,
                        "peak_temp_c": 55.0,
                    },
                },
            }

    monkeypatch.setattr(eval_sft, "GpuEnergyMonitor", _FakeMonitor)
    recorded: dict[str, Any] = {}
    _install_fake_eval_ml(monkeypatch, generated_texts=generations, recorded=recorded)

    rc = eval_sft.main(
        [
            "--gpu-index", "0",
            "--profiles", "lora",
            "--lora-merged", str(merged_dir),
            "--test-jsonl", str(test_jsonl),
            "--base-prompt", str(base_prompt),
            "--logs-dir", str(logs_dir),
            "--idle-baseline-s", "0",
            "--warmup-queries", "0",
        ]
    )
    assert rc == 0

    preds = [json.loads(l) for l in (logs_dir / "eval_predictions_lora.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(preds) == 8

    # Case 0: easy exact
    assert (preds[0]["t1_exact_call_ok"], preds[0]["strict_json_ok"], preds[0]["e2e_exact_ok"]) == (True, True, True)
    # Case 1: parallel 2 atomic calls in reversed order -> t1_tool_ok=True, t1_exact_call_ok=True, strict_json=False, parsed_json=True, e2e_exact=True!
    assert (
        preds[1]["t1_tool_ok"],
        preds[1]["t1_exact_call_ok"],
        preds[1]["strict_json_ok"],
        preds[1]["parsed_json_ok"],
        preds[1]["e2e_exact_ok"],
        preds[1]["e2e_strict_ok"],
    ) == (True, True, False, True, True, False)
    assert preds[1]["num_tool_calls"] == 2
    assert preds[1]["num_llm_turns"] == 2
    # Case 2: sequential multi-turn instead of parallel -> t1_exact=False, 2 tool calls, 3 LLM turns, e2e_exact=True!
    assert (
        preds[2]["t1_tool_ok"],
        preds[2]["t1_exact_call_ok"],
        preds[2]["num_tool_calls"],
        preds[2]["num_llm_turns"],
        preds[2]["e2e_exact_ok"],
    ) == (False, False, 2, 3, True)
    # Case 3: unavailable get_gpu_and_power probe -> unresolved
    assert preds[3]["observations"][0]["ok"] is False
    assert (preds[3]["t1_exact_call_ok"], preds[3]["e2e_exact_ok"], preds[3]["evidence_ok"]) == (True, True, True)
    # Case 4: unseen_combo -> 3 parallel new tools in permuted order match!
    assert (preds[4]["t1_tool_ok"], preds[4]["t1_exact_call_ok"], preds[4]["e2e_exact_ok"], preds[4]["unseen_combo"]) == (
        True, True, True, True
    )
    assert preds[4]["num_tool_calls"] == 3
    # Case 5: no_tool valid
    assert (preds[5]["t1_timing_ok"], preds[5]["num_tool_calls"], preds[5]["e2e_exact_ok"]) == (True, 0, True)
    # Case 6: no_tool false telemetry call
    assert (preds[6]["t1_timing_ok"], preds[6]["num_tool_calls"], preds[6]["e2e_exact_ok"]) == (False, 1, False)
    # Case 7: hallucinated evidence ID
    assert (preds[7]["evidence_ok"], preds[7]["e2e_exact_ok"]) == (False, False)

    summary = json.loads((logs_dir / "eval_summary.json").read_text(encoding="utf-8"))
    lora = summary["profiles"]["lora"]
    # 6 of 8 cases are e2e_exact_ok (cases 0..5)
    assert lora["e2e_exact_count"] == 6
    assert lora["overall"]["pass_rate"] == round(6 / 8, 4)
    assert set(lora["by_query_type"].keys()) == {"easy", "hard", "no_tool"}
    assert lora["slices"]["unresolved"]["count"] == 1
    assert lora["slices"]["unresolved"]["pass_rate"] == 1.0
    assert lora["slices"]["unseen_combo"]["count"] == 1
    assert lora["slices"]["unseen_combo"]["pass_rate"] == 1.0

    # Gross AND idle-subtracted net dynamic energy efficiency metrics
    assert lora["energy"]["energy_j"] == 340.0
    assert lora["energy"]["joules_per_query"] == round(340.0 / 8, 3)
    assert lora["energy"]["joules_per_e2e_correct"] == round(340.0 / 6, 3)
    assert lora["energy"]["net_dynamic_energy_j"] == 240.0
    assert lora["energy"]["net_joules_per_query"] == round(240.0 / 8, 3)
    assert lora["energy"]["net_joules_per_e2e_correct"] == round(240.0 / 6, 3)


def test_eval_sft_zero_e2e_correct_sets_joules_per_e2e_none(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    test_jsonl = tmp_path / "test.jsonl"
    test_jsonl.write_text(json.dumps(_make_tool_needed_row()) + "\n", encoding="utf-8")
    base_prompt = tmp_path / "base.md"
    base_prompt.write_text("synthetic", encoding="utf-8")
    logs_dir = tmp_path / "logs"
    merged_dir = tmp_path / "merged"
    merged_dir.mkdir()

    monkeypatch.setattr(
        subprocess,
        "check_output",
        _mock_nvidia_smi_factory(
            [{"index": 0, "name": "RTX 4090", "mem_used_mib": 100, "mem_total_mib": 24564, "util_pct": 0, "power_w": 25.0}]
        ),
    )

    class _ZeroMonitor:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def start(self, phase: str = "init") -> None:
            pass

        def set_phase(self, phase: str) -> None:
            pass

        def stop(self) -> dict[str, Any]:
            return {
                "gpu_index": 0,
                "idle_avg_power_w": 20.0,
                "overall": {},
                "phases": {"eval_lora": {"energy_j": 100.0, "duration_s": 2.0, "net_dynamic_energy_j": 60.0}},
            }

    monkeypatch.setattr(eval_sft, "GpuEnergyMonitor", _ZeroMonitor)
    recorded: dict[str, Any] = {}
    _install_fake_eval_ml(monkeypatch, generated_texts=["not valid json or tool call"], recorded=recorded)

    assert (
        eval_sft.main(
            [
                "--gpu-index", "0",
                "--profiles", "lora",
                "--lora-merged", str(merged_dir),
                "--test-jsonl", str(test_jsonl),
                "--base-prompt", str(base_prompt),
                "--logs-dir", str(logs_dir),
                "--idle-baseline-s", "0",
                "--warmup-queries", "0",
            ]
        )
        == 0
    )
    summary = json.loads((logs_dir / "eval_summary.json").read_text(encoding="utf-8"))
    assert summary["profiles"]["lora"]["energy"]["joules_per_query"] == 100.0
    assert summary["profiles"]["lora"]["energy"]["joules_per_e2e_correct"] is None
    assert summary["profiles"]["lora"]["energy"]["net_joules_per_query"] == 60.0
    assert summary["profiles"]["lora"]["energy"]["net_joules_per_e2e_correct"] is None


def test_eval_sft_expected_base_sha256_mismatch_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    test_jsonl = tmp_path / "test.jsonl"
    test_jsonl.write_text(json.dumps(_make_no_tool_row()) + "\n", encoding="utf-8")
    base_prompt = tmp_path / "base.md"
    base_prompt.write_text("not the canonical prompt", encoding="utf-8")

    monkeypatch.setattr(
        subprocess,
        "check_output",
        _mock_nvidia_smi_factory(
            [{"index": 0, "name": "RTX 4090", "mem_used_mib": 100, "mem_total_mib": 24564, "util_pct": 0, "power_w": 25.0}]
        ),
    )
    with pytest.raises(ValueError, match="sha256 mismatch"):
        eval_sft.main(
            [
                "--gpu-index", "0",
                "--profiles", "lora",
                "--test-jsonl", str(test_jsonl),
                "--base-prompt", str(base_prompt),
                "--logs-dir", str(tmp_path / "logs"),
                "--idle-baseline-s", "0",
                "--warmup-queries", "0",
                "--expected-base-sha256", "0" * 64,
            ]
        )


def test_eval_sft_rejects_legacy_collect_service_diagnostics_and_final_result(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        subprocess,
        "check_output",
        _mock_nvidia_smi_factory(
            [{"index": 0, "name": "RTX 4090", "mem_used_mib": 100, "mem_total_mib": 24564, "util_pct": 0, "power_w": 25.0}]
        ),
    )
    base_prompt = tmp_path / "base.md"
    base_prompt.write_text("base prompt", encoding="utf-8")

    # 1) Legacy collect_service_diagnostics in tools schema
    row_comp = _make_no_tool_row()
    row_comp["tools"] = list(SIX_TOOL_SCHEMAS[:5]) + [
        {"type": "function", "function": {"name": "collect_service_diagnostics", "description": "legacy", "parameters": {}}}
    ]
    p_comp = tmp_path / "comp.jsonl"
    p_comp.write_text(json.dumps(row_comp) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="collect_service_diagnostics"):
        eval_sft.main(
            ["--gpu-index", "0", "--profiles", "lora", "--test-jsonl", str(p_comp), "--base-prompt", str(base_prompt), "--logs-dir", str(tmp_path / "l1"), "--idle-baseline-s", "0", "--warmup-queries", "0"]
        )

    # 2) Legacy final_result in tools schema
    row_final = _make_no_tool_row()
    row_final["tools"] = list(SIX_TOOL_SCHEMAS) + [
        {"type": "function", "function": {"name": "final_result", "description": "legacy", "parameters": {}}}
    ]
    p_final = tmp_path / "final.jsonl"
    p_final.write_text(json.dumps(row_final) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="final_result"):
        eval_sft.main(
            ["--gpu-index", "0", "--profiles", "lora", "--test-jsonl", str(p_final), "--base-prompt", str(base_prompt), "--logs-dir", str(tmp_path / "l2"), "--idle-baseline-s", "0", "--warmup-queries", "0"]
        )

    # 3) Legacy collect_service_diagnostics in assistant tool_calls
    row_call = _make_tool_needed_row(tool_name="collect_service_diagnostics", tool_args={"checks": ["service_health"]})
    p_call = tmp_path / "call_comp.jsonl"
    p_call.write_text(json.dumps(row_call) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="collect_service_diagnostics"):
        eval_sft.main(
            ["--gpu-index", "0", "--profiles", "lora", "--test-jsonl", str(p_call), "--base-prompt", str(base_prompt), "--logs-dir", str(tmp_path / "l3"), "--idle-baseline-s", "0", "--warmup-queries", "0"]
        )


def test_decision_weights_limit_scope():
    from decision_loss import weights
    text = ('<tool_call>{"name":"one","arguments":{"limit":7}}</tool_call>\n'
            '<tool_call>{"name":"two","arguments":{}}</tool_call>')
    w = weights(text, [(i, i + 1) for i in range(len(text))])
    for word in ("one", "two", "limit", "7", "{}"):
        assert w[text.index(word)] == 2
    assert w[0] == w[-1] == 1.5
    assert w[text.index("name")] == 1
    text = '{"status":"healthy","action_code":"none","summary":"healthy"}'
    assert weights(text, [(text.index("healthy"), text.index("healthy") + 7),
                          (text.index("none"), text.index("none") + 4),
                          (text.rindex("healthy"), text.rindex("healthy") + 7)]) == [2, 2, 1]


def test_decision_loss_matches_dense_reference():
    torch = pytest.importorskip("torch")
    from decision_loss import collate, decision_loss
    batch = collate([
        dict(input_ids=[1, 2, 3], labels=[-100, 2, 3], loss_weights=[0., 1.5, 2.]),
        dict(input_ids=[1, 2, 3, 4], labels=[-100, -100, -100, 4], loss_weights=[0., 0., 0., 1.]),
    ], 0)
    assert batch["attention_mask"].tolist() == [[True, True, True, False], [True] * 4]
    logits = torch.arange(40, dtype=torch.float32).reshape(2, 4, 5).requires_grad_()

    def model(logits_to_keep, **kwargs):
        return types.SimpleNamespace(logits=logits[:, logits_to_keep])

    loss = decision_loss(model, batch, num_items_in_batch=6)
    dense = torch.nn.functional.cross_entropy(
        logits[:, :-1].transpose(1, 2), batch["labels"][:, 1:], reduction="none")
    torch.testing.assert_close(loss, (dense * batch["loss_weights"][:, 1:]).sum() / 6)
    loss.backward()
    assert not logits.grad[1, :2].any()


def test_branch_weights_respect_decision_boundaries():
    from decision_loss import weights

    call = '<tool_call>\n{"name":"a","arguments":{}}\n</tool_call>'
    end = '<|im_end|>'
    text = call + '\n' + call + end
    pos = len(call)
    offsets = [(0, 11), (pos, pos + 1), (pos + 1, pos + 12),
               (len(text) - len(end), len(text))]
    assert weights(text, offsets, kind='parallel', first=True) == [1.5, 3, 3, 1]
    assert weights(text, offsets) == [1.5, 1, 1.5, 1]
    assert weights(call + end, [(pos, pos + len(end))], kind='conditional', first=True) == [3]
    for response in (call, '{"status":"healthy"}'):
        assert weights(response, [(0, 2)], kind='conditional', after_first=True) == [3]
        assert weights(response, [(0, 2)], kind='conditional') == weights(response, [(0, 2)])
