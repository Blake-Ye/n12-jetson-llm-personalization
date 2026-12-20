"""Derive the report's explanatory tables from the same local logs as ./n12 report."""
import csv
import json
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
        ("E4 Q4", "Balanced LoRA", "Stops early, reports healthy", False),
        ("E4 Q8", "Balanced LoRA", "Reports missing evidence", True),
    ]:
        with index["1.7B " + key].open() as stream:
            row, = (r for r in map(json.loads, stream) if r["case_id"] == "test-44-7-second_failed")
        if row["e2e_strict_ok"] != ok:
            raise ValueError("Recheck the illustrated diagnosis")
        yield name, key[-1] + "-bit", row["num_llm_turns"], f"{row['board_j']:.2f}", note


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


def precision_rows():
    for r in records("matched_precision"):
        yield (r["size"], r["method"].removesuffix(" LoRA"), r["matched"],
               f"{float(r['joules_4bit']):.2f}", f"{float(r['joules_8bit']):.2f}",
               f"{float(r['increase_pct']):.1f}\\%")


def tables():
    for name, rows in (("split", split_rows), ("case", example_rows),
                       ("tasks", task_rows), ("matches", precision_rows)):
        # The containing tabular supplies the final row terminator.
        body = (r"\\" + "\n").join(" & ".join(map(str, r)) for r in rows())
        yield OUT / f"{name}.tex", body + "%\n"


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for path, text in tables():
        path.write_text(text)
