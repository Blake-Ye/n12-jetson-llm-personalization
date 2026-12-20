"""Frigg 0.6B paired GGUF probe. Run in outputs/orin-q4-v6 with the pinned llama.cpp build."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import urllib.request

from transformers import AutoTokenizer

RUN = Path("../n12-v7-06bmlHU0hrz")
sys.path.insert(0, str(RUN / "train_scripts"))
from eval_sft import _aggregate
from replay import run_case

MODELS = {"bf16": "Qwen3-0.6B-lora.bf16.gguf", "q4": "Qwen3-0.6B-lora-Q4_K_M.gguf",
          "imat": "Qwen3-0.6B-lora-imat-Q4_K_M.gguf"}
OUT = Path("probe06")
OUT.mkdir(exist_ok=True)
TOKENIZER = AutoTokenizer.from_pretrained(RUN/"model/merged", local_files_only=True)
SYSTEM = (RUN/"prompts/base.md").read_text()


def split(name):
    raw = (RUN/f"v6/{name}.jsonl").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == json.loads((RUN/"v6/manifest.json").read_text())["sha256"][name]
    return list(map(json.loads, raw.splitlines()))


def calibrate():
    rows = split("train")
    groups = {}
    for i, row in enumerate(rows):
        pattern = tuple(len(m["tool_calls"]) for m in row["messages"] if m.get("tool_calls"))
        groups.setdefault(pattern, []).append(i)
    rng = random.Random(42)
    ids = [i for k in sorted(groups) for i in rng.sample(groups[k], len(groups[k])//20)]
    rng.shuffle(ids)
    assert len(set(ids)) == 80
    (OUT/"train_ids.json").write_text(json.dumps(ids))
    with (OUT/"calibration.txt").open("w") as out:
        for i in ids:
            row = rows[i]
            messages = row["messages"]
            messages[0]["content"] = SYSTEM
            for m in messages:
                for t in m.get("tool_calls", []):
                    fn = t["function"]
                    if isinstance(fn["arguments"], str):
                        fn["arguments"] = json.loads(fn["arguments"])
            out.write(TOKENIZER.apply_chat_template(messages, tools=row["tools"], tokenize=False,
                      add_generation_prompt=False, enable_thinking=False))


class Template:
    def render(self, messages, **kwargs):
        return TOKENIZER.apply_chat_template(messages, tokenize=False, **kwargs)


def energy_reader():
    lib = ctypes.CDLL("libnvidia-ml.so.1")
    handle = ctypes.c_void_p()
    if lib.nvmlInit_v2() or lib.nvmlDeviceGetHandleByUUID(os.environ["CUDA_VISIBLE_DEVICES"].encode(), ctypes.byref(handle)):
        raise RuntimeError("NVML GPU UUID")
    def read():
        value = ctypes.c_ulonglong()
        if lib.nvmlDeviceGetTotalEnergyConsumption(handle, ctypes.byref(value)):
            raise RuntimeError("NVML energy")
        return value.value
    return read


def evaluate(key, port, dataset, *, rows=None):
    model = MODELS[key]
    energy = energy_reader()
    if rows is None:
        rows = split(dataset)
    assert len(rows) == {"test": 400, "val": 200, "holdout": 300}[dataset]
    stem = key if dataset == "val" else f"{dataset}-{key}"
    args = argparse.Namespace(port=port, cache=True)
    cmd = ["cuda/bin/llama-server", "-m", model, "--port", str(port), "--host", "127.0.0.1",
           "-c", "4096", "-np", "1", "-ngl", "99", "-fa", "on", "-ctk", "f16", "-ctv", "f16",
           "--cache-ram", "0", "--no-context-shift", "--jinja", "--reasoning-budget", "0", "-lv", "4"]
    with (OUT/f"{stem}.log").open("w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(120):
                if proc.poll() is not None:
                    raise RuntimeError("server exited")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/props",timeout=3) as r:
                        assert Path(json.load(r)["model_path"]).resolve() == Path(model).resolve()
                    break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError("llama-server")
            template = Template()
            warm = split("val")
            for i in [3, 5, 6]:
                run_case(warm[i],i,SYSTEM,template,args)
            results = []
            with (OUT/f"{stem}.jsonl").open("x") as f:
                start = energy()
                t = time.monotonic()
                for i,row in enumerate(rows):
                    result = run_case(row,i,SYSTEM,template,args)
                    results.append(result)
                    print(json.dumps(result), file=f, flush=True)
                seconds = time.monotonic()-t
                end = energy()
            assert end > start
            stats = dict(model=model, bytes=Path(model).stat().st_size, gpu_mj=[start,end], seconds=seconds,
                         j_per_request=(end-start)/1000/len(rows), metrics=_aggregate(results))
            (OUT/f"{stem}.json").write_text(json.dumps(stats,indent=2))
            print(key, stats, flush=True)
        finally:
            proc.terminate()
            proc.wait(timeout=30)


if __name__ == "__main__":
    op = sys.argv[1]
    if op == "calibrate":
        calibrate()
    else:
        evaluate(op, 18160, sys.argv[2] if len(sys.argv)>2 else "val")
