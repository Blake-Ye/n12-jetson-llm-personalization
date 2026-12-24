"""Run one isolated Jetson model at a time against the frozen Q8 manifest."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from urllib.request import urlopen

from guard import check, snapshot

OUT = Path("outputs/jetson-q8")
PY = sys.executable


def log(*args):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *args, flush=True)


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def free(port):
    return not subprocess.check_output(["ss", "-Hln", f"sport = :{port}"])


# Verify frozen cases, prompts and server availability before scheduling a model.
def preflight(cfg):
    subprocess.run([PY, "orin/check.py"], check=True)
    require(free(18081), "experiment port occupied")
    for key, path in [('sha', OUT/'blind.jsonl'), ('val', 'data/v6/val.jsonl'), ('test', 'data/v6/test.jsonl')]:
        require(cfg[key] == digest(path), path)
    sys.path.insert(0, str(Path('train_scripts').resolve()))
    import ablation
    prompts = {"neither": hashlib.sha256(ablation.prompts()["neither"].encode()).hexdigest(),
               "base": digest("prompts/base.md"), "lora": digest("prompts/base.md")}
    seen = {}
    for name, row in cfg['models'].items():
        require(prompts[row['profile']] == row['system_sha256'], name)
        model = row['model']
        if model not in seen:
            seen[model] = digest(model)
        require(seen[model] == row['model_sha256'], model)
    log("checked", len(seen), "weight files")


def idle_server():
    # Only the project's idle default server may be stopped to free memory.
    if free(18080):
        require(subprocess.run(["pgrep", "-x", "llama-server"], stdout=subprocess.DEVNULL).returncode == 1, "other model service")
        return None
    pidpath = Path("outputs/server-18080.pid")
    pid = int(pidpath.read_text())
    proc = Path(f"/proc/{pid}")
    require((proc/"cwd").resolve() == Path.cwd(), "different project")
    require((proc/"exe").resolve() == Path("runtime/build/bin/llama-server").resolve(), "unknown process")
    args = (proc/"cmdline").read_bytes().split(b"\0")
    require(b"models/Qwen3-1.7B-Q4_K_M.gguf" in args and b"18080" in args, "nondefault server")
    require(time.time() - (proc/"fd/1").stat().st_mtime >= 60, "default server recently active")
    for i in range(2):
        if i:
            time.sleep(3)
        with urlopen("http://127.0.0.1:18080/slots", timeout=4) as f:
            slots = json.load(f)
        require(len(slots) == 1 and not slots[0]['is_processing'], "default server busy")
    require(not subprocess.check_output(["ss", "-tnH", "state", "established", "sport = :18080"]), "active user")
    require(pid == int(pidpath.read_text()) and (proc/"cwd").resolve() == Path.cwd(), "server changed")
    return pid


def guard(initial):
    point = snapshot()
    check(point, initial)
    require(point['available_mib'] >= 700, "low available memory")
    require(point['rpm'] > 0, "no fan rotation")
    require(max(point[k] for k in ('cpu', 'gpu', 'tj')) < 67, "thermal stop")
    return point


def stop(child):
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=15)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=10)


# Watch both the server and its evaluation process. Save hardware readings separately for each block.
def block(server, cmd, path, initial, load=False):
    with Path(str(path)+".thermal.jsonl").open('x') as f, Path(str(path)+".log").open('x') as log_file:
        child = subprocess.Popen([PY, "-u", *cmd], stdout=log_file, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + (150 if load else 10800)
            while True:
                point = guard(initial)
                print(json.dumps(point), file=f, flush=True)
                require(server.poll() is None, "model service exited")
                require(time.monotonic() < deadline, "task timeout")
                if child.poll() is not None:
                    require(child.returncode == 0, f"see {path}.log")
                    break
                time.sleep(.25 if load else 2)
        finally:
            stop(child)


# Load one verified weight on the isolated port and release it before starting another.
def run(name, row, cfg, initial):
    size = name.split('-')[0]
    model = row["model"]
    require(free(18081) and free(18080), "occupied port")
    require("15W" in subprocess.check_output(["nvpmodel","-q"], text=True), "wrong power mode")
    require(digest(model) == row["model_sha256"], "weight changed")
    # These MiB thresholds reserve room for loading. The runtime guard stays active afterwards.
    required = {"0.6B":2000, "1.7B":3600, "4B":6050}[size]
    for attempt in range(60):
        before = guard(initial)
        if before['available_mib'] < required and attempt % 12 == 0:
            log(name, 'waiting for load headroom', before)
            # Recheck another queued weight while idle, leaving reclamation to Linux.
            other = next(r for r in cfg['models'].values()
                         if r['model'] != model and r['label'].startswith(size+' '))
            require(digest(other['model']) == other['model_sha256'], 'weight changed')
        elif before['tj'] < 52 and before['available_mib'] >= required:
            break
        time.sleep(5)
    else:
        raise RuntimeError("cooldown or load headroom timeout")
    log(name, "loading", before)
    init = OUT/f"{name}-init.json"
    with init.open('x') as f:
        json.dump(before,f)
    env = dict(os.environ, PORT="18081", MODEL_PATH=model, ALIAS="Qwen3-"+size)
    with (OUT/f"{name}.server.log").open("x") as f:
        server = subprocess.Popen(["bash","orin/serve.sh"], env=env, stdout=f, stderr=subprocess.STDOUT)
    try:
        block(server, ["orin/size_load.py", str(server.pid), str(init)], OUT/(name+"-load"), before, True)
        with urlopen("http://127.0.0.1:18081/props", timeout=5) as f:
            props = json.load(f)
        require(props["build_info"] == cfg["build"] and Path(props["model_path"]).resolve() == Path(model).resolve(), "wrong model or build")
        log(name, "test")
        block(server, ["orin/replay.py","--port","18081","--model",model,"--profile",row["profile"],
                       "--split","test","--per-type","0","--cache","--warm-val","--paced",
                       "--output",str(OUT/name)], OUT/(name+"-test"), before)
        summary = json.loads((OUT/name/"summary.json").read_text())
        meta = json.loads((OUT/name/"metadata.json").read_text())
        require(meta["system_sha256"] == row['system_sha256'] and meta['model_sha256'] == row['model_sha256'], "metadata mismatch")
        require(summary["count"] == 400 and len((OUT/name/'predictions.jsonl').read_text().splitlines()) == 400, "incomplete main test")
        log(name, "test done", summary['strict_success'], summary['board_j_per_query'])
        # The frozen manifest selects which models also run the paired confirmation set.
        if row["confirm"]:
            require(row["profile"] == "lora", "confirmation requires short prompt")
            time.sleep(12)
            log(name, "confirmation")
            block(server, ["orin/closure_run.py","--blind-only",str(OUT),name,model], OUT/(name+"-blind"), before)
            require(len((OUT/(name+"-blind.jsonl")).read_text().splitlines()) == 200, "incomplete confirmation")
    finally:
        stop(server)
    log(name, "complete")


# The exclusive lock prevents concurrent runs and interactive model switches.
def main():
    cfg = json.loads((OUT/'freeze.json').read_text())
    selected = sys.argv[1:] or list(cfg['models'])
    require(len(set(selected)) == len(selected), "duplicate run")
    with open("runtime/weighted-test.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in selected:
            require(name in cfg['models'] and not any(OUT.glob(name+"*")), "unknown or previously started run "+name)
        initial = snapshot()
        guard(initial)
        preflight(cfg)
        pid = idle_server()
        try:
            if pid:
                log("releasing idle default model", pid)
                os.kill(pid,signal.SIGTERM)
                time.sleep(12)
            for i,name in enumerate(selected):
                if i:
                    time.sleep(120)
                run(name,cfg['models'][name],cfg,initial)
        finally:
            if pid:
                time.sleep(15)
                point = guard(initial)
                require(free(18080) and free(18081) and point['available_mib'] > 3400, "check before restoring default")
                subprocess.run(["bash","orin/start.sh"], check=True)
                log("default restored")
        log("queue complete")


if __name__ == '__main__':
    def interrupt(*args):
        raise SystemExit(143)
    signal.signal(signal.SIGTERM, interrupt)
    main()
