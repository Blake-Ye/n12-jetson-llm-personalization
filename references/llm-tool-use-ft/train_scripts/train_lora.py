"""Train Qwen3 LoRA on pure-6-tool core N12 SFT data with full GPU energy logging."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from energy_monitor import GpuEnergyMonitor, query_gpu_info, select_best_gpu

_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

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

FORBIDDEN_LEGACY_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "final_result",
        "collect_service_diagnostics",
    }
)


def _validate_tools_schema(tools: Any, context: str = "") -> None:
    """Validate that ``tools`` contains strictly the 6 core read-only N12 tools."""
    prefix = f"[{context}] " if context else ""
    if not isinstance(tools, list):
        raise ValueError(
            f"{prefix}Expected 'tools' to be a list of 6 tool schemas, got {type(tools).__name__}"
        )
    names: list[str] = []
    for idx, entry in enumerate(tools):
        if not isinstance(entry, dict) or not isinstance(entry.get("function"), dict):
            raise ValueError(f"{prefix}Malformed tool schema at index {idx}")
        fn_name = entry["function"].get("name")
        if not isinstance(fn_name, str) or not fn_name.strip():
            raise ValueError(
                f"{prefix}Missing function name in tool schema at index {idx}"
            )
        names.append(fn_name.strip())
    for forbidden in sorted(FORBIDDEN_LEGACY_TOOL_NAMES):
        if forbidden in names:
            raise ValueError(
                f"{prefix}Legacy '{forbidden}' tool is forbidden in pure-6-tool protocol; got {names}"
            )
    if len(names) != 6 or len(set(names)) != 6 or set(names) != EXPECTED_TOOL_NAMES:
        raise ValueError(
            f"{prefix}Expected strictly the 6 N12 tools {sorted(EXPECTED_TOOL_NAMES)}, "
            f"got {len(names)} tools: {names}"
        )


def _strategy_is_enabled(val: Any) -> bool:
    if val is None:
        return False
    raw = getattr(val, "value", val)
    return str(raw).strip().lower() not in ("", "no", "none", "intervalstrategy.no")


class _EnergyStepLoggerMixin:
    """TrainerCallback mixin logging step metrics and separating train/val_eval/checkpoint_save phases."""

    def __init__(self, log_path: Path, mon: GpuEnergyMonitor) -> None:
        self.fh = log_path.open("w", encoding="utf-8")
        self.mon = mon

    def on_step_begin(
        self, cb_args: Any, state: Any, control: Any, **kwargs: Any
    ) -> None:
        self.mon.set_phase("train")

    def on_epoch_end(
        self, cb_args: Any, state: Any, control: Any, **kwargs: Any
    ) -> None:
        if _strategy_is_enabled(getattr(cb_args, "eval_strategy", None)):
            self.mon.set_phase("val_eval")

    def on_prediction_step(
        self, cb_args: Any, state: Any, control: Any, **kwargs: Any
    ) -> None:
        self.mon.set_phase("val_eval")

    def on_evaluate(
        self, cb_args: Any, state: Any, control: Any, metrics: Any = None, **kwargs: Any
    ) -> None:
        should_save = bool(
            getattr(control, "should_save", False)
        ) or _strategy_is_enabled(getattr(cb_args, "save_strategy", None))
        if should_save:
            self.mon.set_phase("checkpoint_save")
        else:
            self.mon.set_phase("train")

    def on_save(self, cb_args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        max_steps = int(getattr(state, "max_steps", 0) or 0)
        global_step = int(getattr(state, "global_step", 0) or 0)
        if (
            max_steps > 0
            and global_step >= max_steps
            and bool(getattr(cb_args, "load_best_model_at_end", False))
        ):
            self.mon.set_phase("checkpoint_save")
        else:
            self.mon.set_phase("train")

    def on_log(
        self,
        cb_args: Any,
        state: Any,
        control: Any,
        logs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if logs and not self.fh.closed:
            entry = {
                "ts_unix": round(time.time(), 3),
                "step": state.global_step,
                "epoch": round(float(state.epoch or 0.0), 4),
                **{
                    k: (round(v, 6) if isinstance(v, float) else v)
                    for k, v in logs.items()
                },
                **self.mon.current_stats(),
            }
            self.fh.write(json.dumps(entry) + "\n")
            self.fh.flush()

    def close(self) -> None:
        if not self.fh.closed:
            self.fh.close()

    def on_train_end(
        self, cb_args: Any, state: Any, control: Any, **kwargs: Any
    ) -> None:
        self.close()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gpu-index",
        type=int,
        default=None,
        help="Physical GPU index (auto-selects freest GPU if omitted)",
    )
    parser.add_argument("--model-id", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--data-dir", type=Path, default=Path("data/sft_qwen3"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/qwen3-1.7b-n12-lora")
    )
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=3072)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--lr-scheduler-type", default="cosine")
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--save-total-limit", type=int, default=None)
    parser.add_argument(
        "--load-best-model-at-end",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Select the highest closed-loop validation score",
    )
    parser.add_argument("--idle-baseline-s", type=float, default=10.0)
    parser.add_argument("--decision-weighting", action="store_true")
    parser.add_argument("--branch-weighting", action="store_true")
    parser.add_argument("--eval-steps", type=int)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.branch_weighting and not args.decision_weighting:
        parser.error("--branch-weighting requires --decision-weighting")
    if not (0.0 <= args.warmup_ratio < 1.0):
        parser.error(
            f"--warmup-ratio must satisfy 0.0 <= warmup_ratio < 1.0, got {args.warmup_ratio}"
        )
    return args


def _load_rendered_split(
    path: Path,
    tokenizer: Any,
    max_length: int = 3072,
    weighted: bool = False,
    roles: list[str] | None = None,
) -> tuple[list[dict[str, list[int]]], dict[str, Any]]:
    """Expand multi-turn traces into wire-faithful per-assistant-turn examples with strict -100 prompt masking.

    Why per-assistant-turn expansion with precomputed labels:
    1. Qwen3's official chat template with ``enable_thinking=False`` only emits
       ``<think>\\n\\n</think>\\n\\n`` on the final assistant turn (stripping it from earlier
       history turns), whereas inference (``add_generation_prompt=True, enable_thinking=False``
       and ``llama-server --reasoning-budget 0``) ALWAYS prefixes every generated turn with
       ``<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n``. Expanding each assistant turn
       ``messages[:i] -> messages[i]`` guarantees 100% prefix parity between training and
       inference on both telemetry tool-call turns and final raw-JSON ``DiagnosisOutput`` turns.
    2. Qwen3's official chat template lacks TRL's ``{% generation %}`` Jinja tags, so setting
       ``SFTConfig(assistant_only_loss=True)`` fails. Precomputing ``labels`` with ``-100`` on
       every non-assistant token (system, 6 tool schemas, user, tool observations, generation
       prefix, and any post-EOS trailing tokens such as ``\\n`` after ``<|im_end|>``) enforces
       strict assistant-only cross-entropy loss up to and including the assistant's EOS token.
    """
    rows: list[dict[str, list[int]]] = []
    num_conversations = 0
    total_tokens = 0
    supervised_tokens = 0
    masked_post_eos_tokens = 0
    max_seq_len = 0
    truncated_turns = 0
    eos_id = getattr(tokenizer, "eos_token_id", None)

    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        num_conversations += 1
        item = json.loads(line)
        kind = roles[num_conversations - 1] if roles else None
        messages = item["messages"]
        tools = item["tools"]
        _validate_tools_schema(tools, context=f"{path.name} conv={num_conversations}")

        for idx, msg in enumerate(messages):
            if msg.get("role") != "assistant":
                continue
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") if isinstance(tc, dict) else None
                fn_name = fn.get("name") if isinstance(fn, dict) else None
                if fn_name in FORBIDDEN_LEGACY_TOOL_NAMES:
                    raise ValueError(
                        f"Legacy '{fn_name}' tool_call found at {path.name} conv={num_conversations} msg={idx}"
                    )
                if isinstance(fn_name, str) and fn_name not in EXPECTED_TOOL_NAMES:
                    raise ValueError(
                        f"Unknown tool_call '{fn_name}' found at {path.name} conv={num_conversations} msg={idx}"
                    )

            prompt_text = tokenizer.apply_chat_template(
                messages[:idx],
                tools=tools,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            full_text = tokenizer.apply_chat_template(
                messages[: idx + 1],
                tools=tools,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
            if not full_text.startswith(prompt_text):
                raise ValueError(
                    f"Assistant turn prefix mismatch at {path.name} conv={num_conversations} msg={idx}"
                )
            prompt_ids = list(tokenizer.encode(prompt_text, add_special_tokens=False))
            full_ids = list(tokenizer.encode(full_text, add_special_tokens=False))
            if full_ids[: len(prompt_ids)] != prompt_ids:
                completion_ids = list(
                    tokenizer.encode(
                        full_text[len(prompt_text) :], add_special_tokens=False
                    )
                )
                full_ids = prompt_ids + completion_ids

            labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]

            # Mask any trailing tokens after the assistant's EOS token (e.g. '\n' after '<|im_end|>')
            if eos_id is not None:
                for pos in range(len(prompt_ids), len(labels)):
                    if labels[pos] == eos_id:
                        for trail in range(pos + 1, len(labels)):
                            labels[trail] = -100
                            masked_post_eos_tokens += 1
                        break

            if len(full_ids) > max_length:
                truncated_turns += 1
                full_ids = full_ids[:max_length]
                labels = labels[:max_length]

            sup_count = sum(1 for tok_id in labels if tok_id != -100)
            if sup_count == 0:
                raise ValueError(
                    f"Zero supervised assistant tokens at {path.name} conv={num_conversations} msg={idx}"
                )

            row = {"input_ids": full_ids, "labels": labels}
            if weighted:
                from decision_loss import weights
                target = full_text[len(prompt_text):]
                encoded = tokenizer(target, add_special_tokens=False, return_offsets_mapping=True)
                n = len(prompt_ids)
                if encoded["input_ids"][:len(full_ids)-n] != full_ids[n:]:
                    raise ValueError("Target token alignment failed")
                previous = sum(m["role"] == "assistant" for m in messages[:idx])
                w = weights(target, encoded["offset_mapping"], kind=kind,
                            first=previous == 0, after_first=previous == 1)
                row["loss_weights"] = ([0.0] * n + w)[:len(full_ids)]
            rows.append(row)
            total_tokens += len(full_ids)
            supervised_tokens += sup_count
            if len(full_ids) > max_seq_len:
                max_seq_len = len(full_ids)

    stats = {
        "conversations": num_conversations,
        "assistant_turns": len(rows),
        "total_tokens": total_tokens,
        "supervised_tokens": supervised_tokens,
        "masked_post_eos_tokens": masked_post_eos_tokens,
        "supervised_ratio": round(supervised_tokens / total_tokens, 4)
        if total_tokens
        else 0.0,
        "max_seq_len": max_seq_len,
        "truncated_turns": truncated_turns,
    }
    return rows, stats


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    manifest = json.loads((args.data_dir / "manifest.json").read_text())
    roles = None
    if args.branch_weighting:
        raw = (args.data_dir / "roles.jsonl").read_bytes()
        if hashlib.sha256(raw).hexdigest() != manifest["sha256"]["roles"]:
            raise ValueError("roles digest mismatch")
        roles = [json.loads(line)["kind"] for line in raw.splitlines()]
        if len(roles) != len((args.data_dir/"train.jsonl").read_text().splitlines()):
            raise ValueError("Misaligned training labels")
    for split in ("train", "val"):
        if (
            hashlib.sha256((args.data_dir / f"{split}.jsonl").read_bytes()).hexdigest()
            != manifest["sha256"][split]
        ):
            raise ValueError(f"{split} digest mismatch")
    # Select GPU BEFORE importing torch so CUDA_VISIBLE_DEVICES binds cleanly
    if args.gpu_index is None:
        gpu_idx, gpu_name, gpu_info = select_best_gpu()
    else:
        gpu_idx = args.gpu_index
        gpu_name, gpu_info = query_gpu_info(gpu_idx)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    print(f"Selected physical GPU {gpu_idx}: {gpu_name} ({gpu_info})", flush=True)

    logs_dir = args.output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    monitor = GpuEnergyMonitor(
        gpu_index=gpu_idx,
        sample_interval_s=0.5,
        sample_log_path=logs_dir / "train_power_samples.jsonl",
    )
    monitor.start(phase="idle_baseline")

    train_rows: list[dict[str, list[int]]] = []
    val_rows: list[dict[str, list[int]]] = []
    train_data_stats: dict[str, Any] = {}
    val_data_stats: dict[str, Any] = {}
    train_result: Any = None
    val_epoch_metrics: list[dict[str, Any]] = []
    step_cb: Any = None

    try:
        if args.idle_baseline_s > 0:
            print(
                f"Measuring idle GPU baseline for {args.idle_baseline_s:.1f}s...",
                flush=True,
            )
            time.sleep(args.idle_baseline_s)

        monitor.set_phase("load_model")
        import torch
        from datasets import Dataset
        from peft import LoraConfig, TaskType
        from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
        from trl import SFTConfig, SFTTrainer

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is not available in PyTorch (check NVIDIA driver / NVML)."
            )

        from eval_sft import rollouts, _aggregate

        from transformers import Trainer, set_seed
        if args.decision_weighting:
            from functools import partial
            from peft import get_peft_model
            from decision_loss import collate, decision_loss
            set_seed(args.seed)

        class AgentTrainer(Trainer if args.decision_weighting else SFTTrainer):
            if args.decision_weighting:
                compute_loss = staticmethod(decision_loss)

            def evaluate(self, *pos, **kw):
                metrics = super().evaluate(*pos, **kw)
                monitor.set_phase("val_rollout")
                self.model.eval()
                with torch.inference_mode():
                    results = list(rollouts(val_cases, val_cases[0]["messages"][0]["content"],
                                            self.model, tokenizer, torch, batch_size=16))
                scores = _aggregate(results)
                # Select by correct plans and strict diagnoses, giving equal weight
                # to each task family regardless of its frequency.
                by_type = {}
                for kind in sorted({r["query_type"] for r in results}):
                    subset = [r for r in results if r["query_type"] == kind]
                    by_type[kind] = sum(
                        r["plan_ok"] + r["e2e_strict_ok"] for r in subset
                    ) / (2 * len(subset))
                metrics["eval_agent_score"] = sum(by_type.values()) / len(by_type)
                metrics["eval_plan_accuracy"] = scores["plan_accuracy"]
                metrics["eval_strict_success"] = scores["e2e_strict_accuracy"]
                for kind in ("parallel", "conditional"):
                    subset = [r for r in results if r["query_type"] == kind]
                    if subset:
                        for flag in ("plan_ok", "e2e_strict_ok"):
                            metrics[f"eval_{kind}_{flag}"] = sum(r[flag] for r in subset) / len(subset)
                self.log({k: v for k, v in metrics.items() if k.startswith("eval_")})
                monitor.set_phase("checkpoint_save")
                return metrics

        class EnergyStepLogger(_EnergyStepLoggerMixin, TrainerCallback):
            pass

        tokenizer = AutoTokenizer.from_pretrained(args.model_id)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            dtype=torch.bfloat16,
            device_map="auto",
        )
        model.config.use_cache = False

        monitor.set_phase("prepare_data")
        train_rows, train_data_stats = _load_rendered_split(
            args.data_dir / "train.jsonl", tokenizer, max_length=args.max_length, weighted=args.decision_weighting,
            roles=roles,
        )
        val_rows, val_data_stats = _load_rendered_split(
            args.data_dir / "val.jsonl", tokenizer, max_length=args.max_length, weighted=args.decision_weighting
        )
        val_cases = [
            json.loads(line)
            for line in (args.data_dir / "val.jsonl").read_text().splitlines()
            if line.strip()
        ]
        if any(
            stats["truncated_turns"] for stats in (train_data_stats, val_data_stats)
        ):
            raise ValueError(
                "Increase --max-length to avoid truncating supervised turns"
            )
        train_ds = Dataset.from_list(train_rows)
        val_ds = Dataset.from_list(val_rows)
        print(
            f"Prepared assistant-only datasets: train={train_data_stats}, val={val_data_stats}",
            flush=True,
        )

        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=list(_TARGET_MODULES),
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )

        # TRL's built-in assistant_only_loss=True requires {% generation %} Jinja tags
        # absent from Qwen3's official template; we instead pass pre-tokenized input_ids
        # and explicit labels (-100 on all non-assistant and post-EOS tokens) with
        # skip_prepare_dataset=True, which TRL's DataCollatorForLanguageModeling preserves verbatim.
        strategy = "steps" if args.eval_steps else "epoch"
        sft_config = SFTConfig(
            **({"eval_steps": args.eval_steps, "save_steps": args.eval_steps} if args.eval_steps else {}),
            remove_unused_columns=not args.decision_weighting,
            output_dir=str(args.output_dir / "checkpoints"),
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            warmup_steps=args.warmup_ratio,
            lr_scheduler_type=args.lr_scheduler_type,
            weight_decay=args.weight_decay,
            logging_steps=args.logging_steps,
            eval_strategy=strategy,
            save_strategy=strategy,
            save_total_limit=args.save_total_limit,
            load_best_model_at_end=args.load_best_model_at_end,
            metric_for_best_model="eval_agent_score",
            greater_is_better=True,
            bf16=True,
            max_length=args.max_length,
            gradient_checkpointing=False,
            packing=False,
            assistant_only_loss=False,
            dataset_kwargs={"skip_prepare_dataset": True},
            seed=args.seed,
            report_to="none",
        )

        step_cb = EnergyStepLogger(logs_dir / "train_steps.jsonl", monitor)
        options = {"peft_config": peft_config}
        if args.decision_weighting:
            model = get_peft_model(model, peft_config)
            options = {"data_collator": partial(collate, pad_id=tokenizer.pad_token_id)}
        trainer = AgentTrainer(
            model=model,
            args=sft_config,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            processing_class=tokenizer,
            **options,
            callbacks=[step_cb],
        )

        monitor.set_phase("train")
        train_result = trainer.train()

        monitor.set_phase("merge_save")
        adapter_dir = args.output_dir / "adapter"
        merged_dir = args.output_dir / "merged"
        trainer.model.save_pretrained(str(adapter_dir))
        tokenizer.save_pretrained(str(adapter_dir))

        merged_model = trainer.model.merge_and_unload()
        merged_model.config.use_cache = True
        merged_model.save_pretrained(str(merged_dir))
        tokenizer.save_pretrained(str(merged_dir))
        print(
            f"Saved adapter to {adapter_dir} and merged model to {merged_dir}",
            flush=True,
        )

        log_history = list(trainer.state.log_history)
        (logs_dir / "trainer_log_history.json").write_text(
            json.dumps(log_history, indent=2) + "\n",
            encoding="utf-8",
        )
        val_epoch_metrics = [entry for entry in log_history if "eval_loss" in entry]
    finally:
        if step_cb is not None:
            step_cb.close()
        energy_report = monitor.stop()

    idle_baseline = energy_report.get("phases", {}).get("idle_baseline", {})
    summary = {
        "model_id": args.model_id,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "dataset_sha256": manifest["sha256"],
        "gpu_index": gpu_idx,
        "gpu_name": gpu_name,
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "train_data_stats": train_data_stats,
        "val_data_stats": val_data_stats,
        "idle_baseline": idle_baseline,
        "hyperparams": {
            "decision_weighting": args.decision_weighting,
            **({"branch_weighting": True} if args.branch_weighting else {}),
            "eval_steps": args.eval_steps,
            "epochs": args.epochs,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "effective_batch_size": args.batch_size * args.grad_accum,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
            "target_modules": list(_TARGET_MODULES),
            "weight_decay": args.weight_decay,
            "warmup_ratio": args.warmup_ratio,
            "lr_scheduler_type": args.lr_scheduler_type,
            "logging_steps": args.logging_steps,
            "eval_strategy": strategy,
            "save_strategy": strategy,
            "save_total_limit": args.save_total_limit,
            "load_best_model_at_end": args.load_best_model_at_end,
            "metric_for_best_model": "eval_agent_score",
            "greater_is_better": True,
            "packing": False,
            "assistant_only_loss": True,
            "loss_masking": "per_turn_assistant_only_minus_100_post_eos_masked",
            "bf16": True,
            "max_length": args.max_length,
            "idle_baseline_s": args.idle_baseline_s,
            "seed": args.seed,
        },
        "train_metrics": train_result.metrics if train_result is not None else {},
        "val_epoch_metrics": val_epoch_metrics,
        "energy": energy_report,
    }
    summary_path = logs_dir / "train_energy_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
