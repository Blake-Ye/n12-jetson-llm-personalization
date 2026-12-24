"""Run the workstation v6 evaluator against local llama.cpp, single stream."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "runtime/renderer"), str(ROOT / "train_scripts"), str(ROOT)]
from jinja2.sandbox import ImmutableSandboxedEnvironment
from eval_sft import _case_steps, _aggregate


# Render the same chat template as the workstation before passing plain text to llama.cpp.
def renderer():
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda obj: json.dumps(obj, ensure_ascii=False)
    config = json.loads((ROOT / "runtime/tokenizer_config.json").read_text())
    return env.from_string(config["chat_template"])


# VDD_IN covers the whole board. Multiplying millivolts by milliamps gives microwatts.
def power_reader():
    for label in Path("/sys/class/hwmon").glob("hwmon*/in*_label"):
        if label.read_text().strip() == "VDD_IN":
            volts = label.with_name(label.name.replace("label", "input"))
            amps = label.with_name(volts.name.replace("in", "curr", 1))
            return lambda: int(volts.read_text()) * int(amps.read_text()) / 1e6
    raise RuntimeError("Missing VDD_IN rail")


# Take a final reading after the stop signal to cover the end of the request.
def sample(read, done, points, complete, ready):
    while True:
        watts = read()
        points.append((time.monotonic(), watts))
        ready.set()
        if done.is_set():
            complete.set()
            return
        done.wait(0.1)


# Start sampling before the action and join the sampler even if execution raises.
def measured(read, action):
    done, points, complete = threading.Event(), [], threading.Event()
    ready = threading.Event()
    thread = threading.Thread(target=sample, args=(read, done, points, complete, ready))
    thread.start()
    try:
        if not ready.wait(2):
            raise RuntimeError("VDD_IN sampling failed to start")
        rec = action()
    finally:
        done.set()
        thread.join()
    if not complete.is_set() or len(points) < 2 or points[-1][0] - points[0][0] < rec.get("total_latency_ms", 0)/1000 - 0.01:
        raise RuntimeError("Incomplete power samples")
    rec["wall_ms"] = (points[-1][0] - points[0][0])*1000
    # Integrate each pair of watt readings over its actual time interval, in seconds.
    rec["board_j"] = sum((b-a)*(x+y)/2 for (a,x),(b,y) in zip(points, points[1:]))
    rec["power_samples_s_w"] = points
    return rec


# The evaluator yields a prompt history. Feed each completion back until the case returns a score.
def run_case(row, idx, system, template, args):
    steps = _case_steps(row, idx, system, max_tool_calls=6, max_retries=0)
    messages = next(steps)
    turns = []
    while True:
        prompt = template.render(messages=messages, tools=row["tools"],
                                 add_generation_prompt=True, enable_thinking=False)
        payload = dict(prompt=prompt, temperature=0, n_predict=256,
                       cache_prompt=args.cache or (getattr(args, "within", False) and bool(turns)), seed=42, stream=False)
        req = urllib.request.Request(f"http://127.0.0.1:{args.port}/completion",
            data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        start = time.monotonic()
        with urllib.request.urlopen(req, timeout=240) as resp:
            data = json.load(resp)
        elapsed = (time.monotonic() - start) * 1000
        if data.get("truncated"):
            raise RuntimeError(f"Context overflow: {row['case_id']}")
        t = data["timings"]
        cached = t["cache_n"]
        if not payload["cache_prompt"] and cached:
            raise RuntimeError("Unexpected cache hit with caching disabled")
        turns.append(dict(timings=t, prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                          stop_type=data.get("stop_type")))
        try:
            messages = steps.send((data["content"], t["prompt_n"] + cached,
                                   t["predicted_n"], elapsed))
        except StopIteration as stop:
            return dict(stop.value, server_turns=turns)


# Energy per success includes the cost of failed attempts; a zero denominator gives no estimate.
def summary(rows, profile):
    n = len(rows)
    strict = sum(r["e2e_strict_ok"] for r in rows)
    energy = sum(r["board_j"] for r in rows)
    cached = sum(t["timings"]["cache_n"] for r in rows for t in r["server_turns"])
    f1 = []
    for r in rows:
        pred = {o["tool"] for o in r["observations"]}
        gold = set(r["expected_all_tools"])
        f1.append(2 * len(pred & gold) / (len(pred) + len(gold)) if pred or gold else 1)
    seconds = sum(r["wall_ms"] for r in rows)/1000
    turns = [t["timings"] for r in rows for t in r["server_turns"]]
    return dict(count=n, mean_board_w=energy/seconds, prefill_tokens=sum(t["prompt_n"] for t in turns),
                cached_tokens=cached, output_tokens=sum(t["predicted_n"] for t in turns),
                prefill_ms=sum(t["prompt_ms"] for t in turns), sample_f1=sum(f1)/n, plan_accuracy=sum(r["plan_ok"] for r in rows)/n,
                diagnosis_macro_f1=_aggregate(rows)["diagnosis_macro_f1"] if profile != "zero" else None,
                strict_success=strict/n if profile != "zero" else None,
                wall_ms=sum(r["wall_ms"] for r in rows)/n, board_j_per_query=energy/n,
                board_j_per_success=energy/strict if strict and profile != "zero" else None,
                cached_token_ratio=cached/sum(r["total_input_tokens"] for r in rows))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=18080)
    p.add_argument("--profile", choices=["base", "prompt", "zero", "lora", "grounded", "grounded_short", "neither", "route_pair"], default="base")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--per-type", type=int, default=1, help="0 for complete split")
    cache = p.add_mutually_exclusive_group()
    cache.add_argument("--cache", action="store_true")
    cache.add_argument("--within", action="store_true", help="Reuse only after the first turn of each task")
    p.add_argument("--cache-pilot", action="store_true", help="Balanced validation subset and common warmup")
    p.add_argument("--warm-val", action="store_true", help="Prime the slot on validation case 4 before test")
    p.add_argument("--paced", action="store_true", help="Cool between blocks without clearing prefix cache")
    p.add_argument("--output", type=Path, help="New directory for this run")
    p.add_argument("--model", type=Path, default=ROOT/"models/Qwen3-1.7B-Q4_K_M.gguf")
    args = p.parse_args()
    if args.per_type < 0:
        p.error("per-type must be nonnegative")
    with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/props", timeout=15) as resp:
        props = json.load(resp)
    if Path(props["model_path"]).resolve() != args.model.resolve():
        p.error("Wrong resident model. Run from the project root.")
    if args.profile == "lora" and "lora" not in args.model.name.lower():
        p.error("Specify a merged LoRA file named with lora")
    with args.model.open("rb") as fh:
        model_sha = hashlib.file_digest(fh, "sha256").hexdigest()
    folder = ROOT / "data/v6"
    raw = (folder / f"{args.split}.jsonl").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != json.loads((folder/"manifest.json").read_text())["sha256"][args.split]:
        raise ValueError("Dataset hash mismatch")
    system = "" if args.profile == "zero" else (
        ROOT / "prompts" / ("prompt.md" if args.profile == "prompt" else "base.md")).read_text()
    if args.profile in ("neither", "route_pair"):
        import ablation
        system = (ablation.prompts() if args.profile == "neither" else ablation.branch_study())[args.profile]
    elif args.profile in ("grounded", "grounded_short"):
        from n12_agent.prompts import build_system_prompt
        system = build_system_prompt(args.profile, "")
    template = renderer()
    read = power_reader()
    read()
    if args.warm_val:
        if args.split != "test" or not args.cache:
            p.error("--warm-val requires --split test --cache")
        val = (folder/"val.jsonl").read_bytes()
        if hashlib.sha256(val).hexdigest() != json.loads((folder/"manifest.json").read_text())["sha256"]["val"]:
            raise ValueError("Validation hash mismatch")
        warm = json.loads(val.splitlines()[4])
        run_case(warm, 4, system, template, argparse.Namespace(port=args.port, cache=False))
    out = args.output or ROOT/"outputs"/f"{args.profile}-{args.split}-{time.time_ns()}"
    out.mkdir()
    pause_s = 5 if args.paced else 0
    (out/"metadata.json").write_text(json.dumps(dict(vars(args), model_sha256=model_sha, pause_s=pause_s,
        data_sha256=digest, system_sha256=hashlib.sha256(system.encode()).hexdigest(),
        build=props.get("build_info"), rail="VDD_IN", sample_period_s=0.1), default=str))
    if args.cache_pilot:
        if args.split != "val":
            p.error("pilot requires val")
        warm = json.loads(raw.splitlines()[4])
        # A disjoint single query primes the same slot for every treatment.
        run_case(warm, 4, system, template, argparse.Namespace(port=args.port, cache=False))
    counts = {}
    rows = []
    with (out/"predictions.jsonl").open("x") as log:
        for idx, line in enumerate(raw.splitlines()):
            row = json.loads(line)
            kind = row["query_type"]
            if args.cache_pilot:
                if idx not in (0, 2, 3, 5, 6, 7, 9, 14):
                    continue
            elif args.per_type and counts.get(kind, 0) >= args.per_type:
                continue
            counts[kind] = counts.get(kind, 0) + 1
            if args.paced:
                from guard import snapshot
                if rows and (len(rows) == 5 or len(rows) % 25 == 0):
                    time.sleep(pause_s)
                if snapshot()["tj"] >= 62:
                    for _ in range(60):
                        time.sleep(5)
                        if snapshot()["tj"] < 56:
                            break
                    else:
                        raise RuntimeError("Cooldown timeout")
            rec = measured(read, lambda: run_case(row, idx, system, template, args))
            rows.append(rec)
            print(json.dumps(rec), file=log, flush=True)
            print(out.name, kind, rec["case_id"], rec["plan_ok"], rec["e2e_strict_ok"],
                  round(rec["wall_ms"]), round(rec["board_j"], 2), flush=True)
    report = summary(rows, args.profile)
    (out/"summary.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
