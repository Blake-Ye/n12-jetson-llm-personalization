"""Operator-only controls for the project's single-slot Orin service."""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import termios
import time
from urllib.request import urlopen


VARIANTS = {
    "balanced": "Balanced LoRA", "branch": "Branch LoRA",
    "standard": "Standard LoRA", "stock": "Base (stock)",
    "reference": "Base (paper)", "legacy": "Base (legacy)",
}
DESCRIPTIONS = {
    "balanced": "Branch training with more evenly sampled question templates.",
    "branch": "Paired examples teach when to stop or call another tool.",
    "standard": "Trained on the original diagnostic dataset.",
    "stock": "Default weights from the Jetson installer.",
    "reference": "Reference weights for the paper's Base and Prompt runs.",
    "legacy": "Earlier base weights kept for comparison.",
}
MINIMUM_MIB = {
    "0.6B": {"Q4": 1800, "Q8": 2000},
    "1.7B": {"Q4": 3000, "Q8": 3600},
    "4B": {"Q4": 4200, "Q8": 6050},
}


# Map one weight file to its public shortcut, prompt profile and memory requirement.
@dataclass(frozen=True)
class Preset:
    size: str
    quant: str
    path: str
    variant: str

    @property
    def minimum_mib(self):
        return MINIMUM_MIB[self.size][self.quant]

    @property
    def profile(self):
        return "lora" if self.variant in ("balanced", "branch", "standard") else "base"

    @property
    def alias(self):
        return "Qwen3-" + self.size

    @property
    def key(self):
        if not self.variant:
            return Path(self.path).name
        method = {"balanced": "", "stock": "-base"}.get(self.variant, "-" + self.variant)
        return f"{self.size}{method}-{self.quant}".lower()

    @property
    def label(self):
        if not self.variant:
            return self.path
        return f"{self.size:<4}  {self.quant}  {VARIANTS[self.variant]}"

    @property
    def description(self):
        return DESCRIPTIONS.get(self.variant, self.path)

    @property
    def installed(self):
        return Path(self.path).is_file()

    @property
    def state(self):
        if not self.variant:
            return "Unconfigured"
        return "" if self.installed else "Missing"


def controls(variant):
    for size in ("0.6B", "1.7B", "4B"):
        tag = "lora" if variant == "standard" else ("base" if size == "4B" else "tied")
        yield Preset(size, "Q4", f"models/weighted-v6/Qwen3-{size}-{tag}-Q4_K_M.gguf", variant)
        yield Preset(size, "Q8", f"models/q8-controls-v1/Qwen3-{size}-{tag}-Q8_0.gguf", variant)


# IDs are public shortcuts. Append new presets; never renumber on partial installs.
PRESETS = (
    Preset("0.6B", "Q8", "models/sizes-v1/06-e4-lora-q8.gguf", "balanced"),
    Preset("1.7B", "Q8", "models/e4-v1/17-lora-q8.gguf", "balanced"),
    Preset("4B", "Q4", "models/sizes-v1/4b-e4-lora-q4.gguf", "balanced"),
    Preset("0.6B", "Q4", "models/06-q4-control/06-e4-lora-q4.gguf", "balanced"),
    Preset("1.7B", "Q4", "models/e4-v1/17-lora-q4.gguf", "balanced"),
    Preset("4B", "Q8", "models/sizes-v1/4b-e4-lora-q8.gguf", "balanced"),
    Preset("1.7B", "Q4", "models/Qwen3-1.7B-Q4_K_M.gguf", "stock"),
    Preset("0.6B", "Q4", "models/06-q4-control/06-e3-lora-q4.gguf", "branch"),
    Preset("0.6B", "Q8", "models/follow-80G4wjLA/06-lora-q8.gguf", "branch"),
    Preset("1.7B", "Q4", "models/follow-80G4wjLA/17-lora-q4.gguf", "branch"),
    Preset("1.7B", "Q8", "models/follow-80G4wjLA/17-lora-q8.gguf", "branch"),
    Preset("4B", "Q4", "models/sizes-v1/4b-e3-lora-q4.gguf", "branch"),
    Preset("4B", "Q8", "models/q8-controls-v1/Qwen3-4B-branch-lora-Q8_0.gguf", "branch"),
    *controls("standard"),
    *controls("reference"),
    Preset("0.6B", "Q4", "models/weighted-v6/Qwen3-0.6B-base-Q4_K_M.gguf", "legacy"),
    Preset("1.7B", "Q4", "models/weighted-v6/Qwen3-1.7B-base-Q4_K_M.gguf", "legacy"),
)
SHORTCUTS = {"0.6b": "0.6b-q8", "1.7b": "1.7b-q8", "4b": "4b-q4", "base": "1.7b-base-q4"}
PID = Path("outputs/server-18080.pid")


# Resolve the user-facing ID or shortcut against the fixed preset order.
def resolve(key):
    key = key.strip().lower()
    key = SHORTCUTS.get(key, key)
    for i, p in enumerate(PRESETS, 1):
        if key in (str(i), p.key, p.path.lower()):
            return p
    matches = [p for p in PRESETS if Path(p.path).name.lower() == key]
    if len(matches) == 1:
        return matches[0]
    if matches:
        raise ValueError("Ambiguous filename. Choose a model: " + ", ".join(p.key for p in matches))
    raise ValueError("Unknown model. Use ./chat models or /models.")


def get(path):
    with urlopen("http://127.0.0.1:18080/" + path, timeout=2) as response:
        return json.load(response)


def current():
    props = get("props")
    for p in PRESETS:
        if Path(props.get("model_path", "")).resolve() == Path(p.path).resolve() and props.get("model_alias") == p.alias:
            return p
    raise RuntimeError("The current server path or alias is not a known preset.")


def ss(*args):
    return subprocess.check_output(["ss", *args], text=True).strip()


def need(ok, reason):
    if not ok:
        raise RuntimeError(reason)


# Check process identity, working directory, socket and model arguments before stopping anything.
def owned(p, pid):
    proc = Path(f"/proc/{pid}")
    args = (proc/"cmdline").read_bytes().decode().split("\0")
    need(pid > 1 and pid == int(PID.read_text()) and proc.stat().st_uid == os.getuid()
         and (proc/"cwd").resolve() == Path.cwd()
         and (proc/"exe").resolve() == Path("runtime/build/bin/llama-server").resolve()
         and f"pid={pid}," in ss("-Hlnpt", "sport = :18080"), "Cannot verify server ownership. No change made.")
    for flag, value in (("--port", "18080"), ("--host", "127.0.0.1"), ("-m", p.path), ("--alias", p.alias)):
        need((flag, value) in zip(args, args[1:]), "Server arguments do not match. No change made.")


# Pin the process by file descriptor and confirm it stays idle across two samples.
def stop_idle(p):
    pid = int(PID.read_text())
    fd = os.pidfd_open(pid)
    try:
        for _ in range(2):
            owned(p, pid)
            need(current() == p, "The active model changed.")
            slots = get("slots")
            need(len(slots) == 1 and slots[0].get("is_processing") is False, "Server busy. Try again later.")
            time.sleep(.25)
        need(not ss("-tnH", "state", "established", "sport = :18080"), "Active connection. Try again later.")
        owned(p, pid)
        signal.pidfd_send_signal(fd, signal.SIGTERM)
        need(select.select([fd], [], [], 15)[0], "Timed out waiting for the server to exit.")
    finally:
        os.close(fd)


def archived_hash(p):
    # Use the same archived hashes as the Q8 experiment, if installed.
    manifest = Path("outputs/jetson-q8/freeze.json")
    if not manifest.is_file():
        return
    try:
        records = json.loads(manifest.read_text())["models"].values()
        return next((r["model_sha256"] for r in records if r["model"] == p.path), None)
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise RuntimeError(f"Invalid weight manifest: {manifest}") from exc


def verify_large_weight(p, expected, guard, initial, progress):
    progress(f"Verifying {p.key} while waiting for memory…")
    digest = hashlib.sha256()
    with open(p.path, "rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            digest.update(chunk)
            if f.tell() % (128 * 1024 * 1024) == 0:
                guard.check(guard.snapshot(), initial)
    need(digest.hexdigest() == expected, f"Weight checksum mismatch: {p.key}")


# Give the previous model time to release RAM. Never relax the target memory threshold.
def wait_for_memory(p, guard, initial, progress):
    large = p.size == "4B" and p.quant == "Q8"
    started = time.monotonic()
    timeout = 60 if large else 12
    next_update = started
    # Match q8_queue: sequentially verify a second same-size weight if needed.
    # Never require an extra file on a partial install or load the other model.
    checks = [p] if large else []
    if large:
        variant = "standard" if p.variant == "reference" else "reference"
        control = resolve(f"4b-{variant}-q8")
        if control.installed:
            checks.append(control)
    check_after = started + 2
    while True:
        point = guard.snapshot()
        guard.check(point, initial)
        available = point["available_mib"]
        if available >= p.minimum_mib:
            return
        now = time.monotonic()
        memory = f"{available} MiB available, {p.minimum_mib} MiB required"
        alternative = f" Try {p.key.removesuffix('-q8')}-q4." if large else ""
        need(now-started < timeout, f"{memory} ({p.minimum_mib-available} MiB short).{alternative}")
        if now >= next_update:
            progress(f"Waiting for memory: {memory} · {int(now-started)}s")
            next_update = now + 5
        if checks and now >= check_after:
            candidate = checks.pop(0)
            expected = archived_hash(candidate)
            if expected:
                verify_large_weight(candidate, expected, guard, initial, progress)
            check_after = time.monotonic() + 2
            continue
        time.sleep(.5)


# Publish the new PID only after health, socket ownership and model identity agree.
def launch(p, guard, initial, progress=lambda message: None):
    wait_for_memory(p, guard, initial, progress)
    need(not ss("-Hln", "sport = :18080 or sport = :18081"), "Server port already in use.")
    progress(f"Loading {p.label}…")
    log = Path(f"outputs/server-{time.time_ns()}.log")
    with log.open("xb") as out:
        child = subprocess.Popen(["bash", "orin/serve.sh"], start_new_session=True,
                                 stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                 env=dict(os.environ, PORT="18080", MODEL_PATH=p.path, ALIAS=p.alias))
    try:
        deadline = time.monotonic() + 120
        while child.poll() is None and time.monotonic() < deadline:
            guard.check(guard.snapshot(), initial)
            try:
                ready = get("health").get("status") == "ok"
            except OSError:
                ready = False
            if ready:
                need(current() == p and f"pid={child.pid}," in ss("-Hlnpt", "sport = :18080"),
                     "Server weights or PID do not match the selected model.")
                temp = PID.with_suffix(f".{child.pid}.tmp")
                temp.write_text(f"{child.pid}\n")
                temp.replace(PID)
                return
            time.sleep(.4)
        raise RuntimeError(f"Model failed to start. See {log}")
    except BaseException:
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=15)
        raise


def recovery_baseline(guard, initial):
    # The failed child has exited. Swap may stay allocated after memory recovers.
    # Keep the original overcurrent counters and require a stable recovery window.
    point = guard.snapshot()
    if point["swap_mib"] <= initial["swap_mib"]:
        return initial
    baseline = dict(initial, swap_mib=point["swap_mib"])
    guard.check(point, baseline)
    time.sleep(1)
    settled = guard.snapshot()
    guard.check(settled, baseline)
    need(settled["swap_mib"] <= point["swap_mib"], "Swap usage still rising.")
    need(settled["tj"] < 60 and settled["rpm"] > 0, "Board not ready for recovery.")
    return dict(initial, swap_mib=settled["swap_mib"])


# Serialize reloads with experiments and validate both files before releasing the old model.
def switch(previous, target, progress=lambda message: None):
    from orin import guard

    with open("runtime/weighted-test.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        need(not ss("-Hln", "sport = :18081"), "An experiment server is running.")
        need(os.access("runtime/build/bin/llama-server", os.X_OK)
             and Path("orin/serve.sh").is_file(), "Project server not installed.")
        for p in (target, previous):
            if p:
                with open(p.path, "rb") as f:
                    need(f.read(4) == b"GGUF", f"Invalid weight file: {p.path}")
        initial = guard.snapshot()
        guard.check(initial, initial)
        need(initial["tj"] < 60 and initial["rpm"] > 0, "Wait for the board to cool or check the fan.")
        # Keep the previous preset available for recovery if startup fails.
        if previous:
            progress(f"Releasing {previous.label}…")
            stop_idle(previous)
        else:
            need(subprocess.run(["pgrep", "-x", "llama-server"], stdout=subprocess.DEVNULL).returncode == 1,
                 "Another model server is running.")
        try:
            launch(target, guard, initial, progress)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            if previous:
                try:
                    progress(f"Restoring {previous.label}…")
                    launch(previous, guard, recovery_baseline(guard, initial), progress)
                except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as recovery:
                    raise RuntimeError(f"Switch failed: {exc}. Recovery failed: {recovery}") from recovery
                raise RuntimeError(f"Switch failed. Restored {previous.key}: {exc}") from exc
            raise


# Share one checked switch path between the menu, slash commands and the shell launcher.
class Controller:
    @property
    def presets(self):
        # Show new files, but don't guess the alias, prompt or memory budget.
        known = {Path(p.path) for p in PRESETS}
        extra = sorted(p for p in Path("models").rglob("*")
                       if p.suffix.lower() == ".gguf" and p not in known and p.is_file())
        return PRESETS + tuple(Preset("?", "?", "".join(c if c.isprintable() else "?" for c in str(p)), "")
                               for p in extra)

    def __init__(self):
        self.active = current() if ss("-Hln", "sport = :18080") else None

    @property
    def label(self):
        return self.active.label if self.active else "offline"

    def listing(self):
        models = self.presets
        lines = [f"Qwen3  ·  {sum(p.installed for p in models)} installed  ·  ID / Size / Quant / Variant / Shortcut"]
        for i, p in enumerate(models, 1):
            state = "Active" if p == self.active else p.state
            if not p.variant:
                lines.append(f"  {i:2}  {state}  {p.path}")
            else:
                lines.append(f"  {i:2}  {p.label:<26}  {p.key:<18}  {state}".rstrip())
        return "\n".join(lines)

    def verify(self):
        need(self.active and current() == self.active and get("health").get("status") == "ok",
             "Server changed or offline. Reopen ./chat or use ./chat use 2.")

    def select(self, key, progress=lambda message: None):
        target = resolve(key)
        if target == self.active:
            self.verify()
            return target
        # Let the transaction finish even if the user presses Ctrl+C during a reload.
        def notify(message):
            # A disconnected terminal must not prevent service recovery.
            try:
                progress(message)
            except Exception:
                pass

        old = signal.signal(signal.SIGINT, lambda *_: None)
        try:
            with quiet_input():
                switch(self.active, target, notify)
        except subprocess.SubprocessError as exc:
            raise RuntimeError(f"Server check failed: {exc}") from exc
        finally:
            signal.signal(signal.SIGINT, old)
        self.active = target
        return target


@contextmanager
def quiet_input():
    """Don't echo or replay navigation keys after the picker closes."""
    if not sys.stdin.isatty():
        yield
        return
    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    quiet = saved.copy()
    quiet[3] &= ~termios.ECHO
    termios.tcsetattr(fd, termios.TCSANOW, quiet)
    try:
        yield
    finally:
        termios.tcsetattr(fd, termios.TCSAFLUSH, saved)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="./chat", description="Jetson diagnostics · /tools for tools · /models to select weights")
    parser.add_argument("action", nargs="?", help="models (pick) | list | status | use ID or NAME | ID (switch and chat)")
    parser.add_argument("key", nargs="?")
    parser.add_argument("--pid", type=int)
    parser.add_argument("--health-port", type=int)
    parser.add_argument("--health-path", default="/health")
    parser.add_argument("--log-path")
    parser.add_argument("--log")
    parser.add_argument("--trace", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--plain", action="store_true")
    args = parser.parse_args(argv)
    if (args.action == "use") != bool(args.key):
        parser.error("Usage: ./chat use 2 or ./chat 2")
    if args.pid is not None and args.pid < 1:
        parser.error("--pid must be positive")
    if args.health_port is not None and not 1 <= args.health_port <= 65535:
        parser.error("--health-port must be in 1..65535")
    ctl = Controller()
    if args.action == "list" or (args.action == "models" and not (sys.stdin.isatty() and sys.stdout.isatty())):
        print(ctl.listing())
        return 0
    if args.action == "models":
        from n12_chat.chat_session import with_ui
        try:
            args.key = with_ui(args.plain, lambda ui: ui.choose_model(ctl))
        except (KeyboardInterrupt, EOFError):
            return 0
        if not args.key:
            return 0
        args.action = "use"
    if args.action == "status":
        ctl.verify()
        print(f"OK  127.0.0.1:18080  Qwen3  {ctl.label}  {ctl.active.key}")
        return 0
    if args.action:
        target = resolve(args.key or args.action)
        print(f"Checking model  {target.label}  ·  {target.key}", flush=True)
        ctl.select(target.key, progress=lambda message: print(message, flush=True))
        print(f"Verified  {ctl.label}", flush=True)
        if args.action == "use":
            return 0
    ctl.verify()
    from n12_agent.__main__ import main as cli
    opts = ["--chat", "--backend", "local", "--model-port", "18080", "--telemetry", "jetson",
            "--cache-mode", "prefix", "--profile", ctl.active.profile, "--model", ctl.active.alias]
    opts.append("--trace" if args.trace else "--no-trace")
    for key in ("pid", "health_port", "health_path", "log_path", "log", "plain"):
        val = getattr(args, key)
        if val is not None and val is not False:
            opts.append("--" + key.replace("_", "-"))
            if val is not True:
                opts.append(str(val))
    return cli(opts, controller=ctl)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
        sys.exit(f"Error  {exc}")
