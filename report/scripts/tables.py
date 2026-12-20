"""Derive the report's explanatory tables from the same local logs as ./n12 report."""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "platforms/workstation/data/v6"
RESULTS = ROOT / "results/closure"
OUT = ROOT / "report/generated"


def records(table):
    with (RESULTS / f"{table}.csv").open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def split_rows():
    splits = json.loads((DATA / "manifest.json").read_text())["splits"]
    total = sum(r["cases"] for r in splits.values())
    for split, name, use in (("train", "Training", "Fit adapters"),
                             ("val", "Validation", "Select candidates"),
                             ("test", "Test", "Compare systems")):
        r = splits[split]
        n = r["cases"]
        if len(r["query_type"]) != 4 or set(r["query_type"].values()) != {n // 4}:
            raise ValueError(f"Revisit equal-share interpretation for {split}")
        yield name, f"{n:,}", f"{100*n/total:.2f}\\%", n // 4, r["groups"], use


def example_rows():
    index = {r["model"]: ROOT / r["predictions"] for r in records("metrics") if r["platform"] == "Jetson"}
    for key, name, note, ok in [
        ("Neither Q4", "Prompt", "Calls both probes at once", False),
        ("E0 Q4", "Standard LoRA", "Reports missing evidence", True),
        ("E3 Q4", "Branch LoRA", "Stops early, reports healthy", False),
        ("E4 Q4", "Balanced LoRA", "Stops early, reports healthy", False),
    ]:
        with index["1.7B " + key].open() as stream:
            row, = (r for r in map(json.loads, stream) if r["case_id"] == "test-44-7-second_failed")
        if row["e2e_strict_ok"] != ok:
            raise ValueError("Recheck the illustrated diagnosis")
        yield name, row["num_llm_turns"], f"{row['board_j']:.2f}", note


def task_rows():
    data = {(r["method"], r["query_type"]): r for r in records("by_task")
            if r["size"] == "1.7B" and r["precision"] == "4-bit"}
    tasks = {"no_tool": "No tool", "single": "Single", "parallel": "Parallel", "conditional": "Conditional"}
    total = sum(int(data["Prompt", kind]["n"]) for kind in tasks)
    for kind, name in tasks.items():
        prompt, standard = data["Prompt", kind], data["Standard LoRA", kind]
        delta = float(standard["joules"]) - float(prompt["joules"])
        contribution = delta * int(prompt["n"]) / total
        cells = [f"{float(row[field]):.2f}" for field in ("output_tokens", "joules") for row in (prompt, standard)]
        yield name, *cells, f"${contribution:+.3f}$"


SIZES = ("0.6B", "1.7B", "4B")
METHODS = {"Minimal": "Base", "Neither": "Prompt", "E0": "Standard", "E3": "Branch", "E4": "Balanced"}


def main_runs():
    runs = {r["model"]: r for r in records("metrics")
            if r["platform"] == "Jetson" and r["model"].endswith(" Q4")}
    if set(runs) != {f"{s} {m} Q4" for s in SIZES for m in METHODS}:
        raise ValueError("Expected the full 3 by 5 Jetson comparison")
    return runs


def quality_rows():
    runs = main_runs()
    for size in SIZES:
        for m, name in METHODS.items():
            r = runs[f"{size} {m} Q4"]
            if int(r["n"]) != 400:
                raise ValueError(r["model"])
            rates = [f"{100*float(r[k]):.2f}" for k in ("sample_f1", "plan", "diagnosis_macro_f1", "strict_fraction")]
            costs = [f"{float(r[k]):.2f}" for k in ("mean_w", "seconds_per_query", "j_per_query", "j_per_success")]
            label = (r"\midrule " if size != SIZES[0] else "") + size if m == "Minimal" else ""
            yield label, name, *rates, *costs


def confirmation_rows():
    runs = {r["model"]: r for r in records("generalization")
            if r["platform"] == "Jetson" and r["dataset"] == "e4-confirmation" and r["model"].endswith(" Q4")}
    for size in SIZES:
        for i, m in enumerate(("E0", "E3", "E4") if size == "4B" else ("E3", "E4")):
            r = runs[f"{size} {m} Q4"]
            if (int(r["conditional_n"]), int(r["pair_n"])) != (200, 100):
                raise ValueError(r["model"])
            label = (r"\midrule " if size != SIZES[0] else "") + size if i == 0 else ""
            yield (label, METHODS[m], r["plan_count"], r["stop_pass"], r["continue_pass"],
                   r["strict_count"], r["pair_strict_count"], f"{float(r['seconds_per_query']):.2f}",
                   f"{float(r['j_per_query']):.2f}")


def deployment_rows():
    runs = main_runs()
    training = {r["model"]: json.loads((ROOT/r["source"]).read_text())["energy"]["overall"]["energy_j"]
                for r in records("training")}
    paired = {(r["left"],r["right"]): r for r in records("paired") if r["platform"] == "Jetson"}
    for size in SIZES:
        for m in ("E3", "E4"):
            key, base = f"{size} {m} Q4", f"{size} Neither Q4"
            joules = training[f"{size} {m}"]
            def crossing(reference, metric):
                saving = float(runs[reference][metric]) - float(runs[key][metric])
                return f"{math.ceil(joules/saving):,}" if saving > 0 else "None"
            # The archive reports LoRA minus Prompt. Savings reverse the sign and interval endpoints.
            r = paired[key,base]
            bounds = [-float(r["j_per_query_"+k]) for k in ("high","low")]
            label = (r"\midrule " if size != SIZES[0] else "") + size if m == "E3" else ""
            yield (label, METHODS[m], f"{joules:,.0f}", f"{-float(r['j_per_query']):.2f}",
                   f"$[{bounds[0]:.2f}, {bounds[1]:.2f}]$", crossing(base,"j_per_query"),
                   crossing(base,"j_per_success"), crossing("4B Neither Q4","j_per_query"))


def diagnosis_rows():
    runs = main_runs()
    for m in ("E0", "E3", "E4"):
        path = ROOT/runs[f"0.6B {m} Q4"]["predictions"]
        rows = list(map(json.loads, path.read_text().splitlines()))
        counts = [sum(r["query_type"] == kind and r["e2e_strict_ok"] for r in rows)
                  for kind in ("no_tool", "single", "parallel", "conditional")]
        growth = [r for r in rows if r["gold_status"] == "memory_growth"]
        recalled = sum(r["pred_status"] == "memory_growth" for r in growth)
        missed = sum(r["plan_ok"] and r["pred_status"] != "memory_growth" for r in growth)
        yield METHODS[m], *counts, f"{recalled}/{len(growth)}", missed


def tables():
    for name, rows in (("split", split_rows), ("case", example_rows),
                       ("quality", quality_rows), ("confirmation", confirmation_rows),
                       ("deployment", deployment_rows), ("tasks", task_rows), ("diagnosis", diagnosis_rows)):
        # The containing tabular supplies the final row terminator.
        body = (r"\\" + "\n").join(" & ".join(map(str, r)) for r in rows())
        yield OUT / f"{name}.tex", body + "%\n"


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for path, text in tables():
        path.write_text(text)
