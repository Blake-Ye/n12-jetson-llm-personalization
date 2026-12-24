"""CLI entry point for teacher replay and SFT export."""

import argparse
import json
import sys
from pathlib import Path

from n12_agent.backends import build_model, configure_test_model
from n12_agent.schemas import SCENARIOS
from teacher_distillation.teacher_rollout import distill_cases, load_cases


# Keep teacher credentials and output paths in the collection command, outside the Jetson CLI.
def main(argv=None):
    parser = argparse.ArgumentParser(prog="./n12 distill", description=__doc__)
    parser.add_argument("--input", "--distill-input", required=True, type=Path,
                        help="Replay cases in JSON or JSONL format.")
    parser.add_argument("--output", "--distill-output", required=True, type=Path,
                        help="Append accepted SFT examples to this JSONL file.")
    parser.add_argument("--backend", choices=("local", "deepseek", "test"), default="local")
    parser.add_argument("--model", help="Teacher model name.")
    parser.add_argument("--student-model", default="Qwen3-1.7B")
    parser.add_argument("--model-port", type=int, default=8080)
    parser.add_argument("--api-key")
    parser.add_argument("--base-url")
    parser.add_argument("--scenario", choices=SCENARIOS, default="healthy",
                        help="Response scenario for the offline test backend.")
    parser.add_argument("--pretty", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.model_port <= 65535:
        parser.error("--model-port must be in 1..65535")
    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output must be different files.")
    try:
        cases = load_cases(args.input)
        model, name = build_model(backend=args.backend, model_name=args.model,
                                  local_port=args.model_port, api_key=args.api_key,
                                  base_url=args.base_url)
        configure_test_model(model, "replay", args.scenario)
        stats = distill_cases(cases, model, name, args.output, args.student_model, args.backend)
    except (OSError, ValueError) as exc:
        print(f"Distillation error: {exc}", file=sys.stderr)
        return 1
    if args.pretty:
        print(f"Distillation complete: total={stats['total']} accepted={stats['accepted']} "
              f"rejected={stats['rejected']} output={args.output}")
    else:
        print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
