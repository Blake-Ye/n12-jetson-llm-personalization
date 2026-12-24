"""Exercise board model changes without touching a real process or GPU."""

import csv
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "service"))
import model_switch as board


def test_catalog_covers_experiment_weights_and_disambiguates_names():
    root = Path(__file__).resolve().parents[3]
    by_path = {p.path: p for p in board.PRESETS}
    assert len(by_path) == len(board.PRESETS) == 27
    with (root / "results/closure/precision.csv").open() as f:
        for row in csv.DictReader(f):
            metadata = json.loads((root / row["predictions"]).with_name("metadata.json").read_text())
            preset = by_path[metadata["model"]]
            assert preset.size == row["size"]
            assert preset.quant == row["model"].split()[-1]
            assert preset.profile == ("base" if metadata["profile"] == "neither" else metadata["profile"])
            assert preset.variant == {"E4": "balanced", "E3": "branch", "E0": "standard",
                                      "Minimal": "reference", "Neither": "reference"}[row["model"].split()[1]]
    for q in ("q4", "q8"):
        with pytest.raises(ValueError, match="Ambiguous"):
            board.resolve(f"17-lora-{q}.gguf")
        assert board.resolve(f"models/follow-80G4wjLA/17-lora-{q}.gguf").variant == "branch"
        assert board.resolve(f"models/e4-v1/17-lora-{q}.gguf").variant == "balanced"


def test_new_gguf_visible_but_not_automatically_loadable(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(board, "ss", lambda *a: "")
    ctl = board.Controller()
    extra = Path("models/new/experimental.GGUF")
    extra.parent.mkdir(parents=True)
    extra.touch()
    assert "Unconfigured  models/new/experimental.GGUF" in ctl.listing()
    with pytest.raises(ValueError, match="Unknown model"):
        ctl.select("28")


def test_stable_slots_and_no_restart_for_current_model(monkeypatch):
    assert [board.resolve(k).key for k in ("0.6b", "1.7b", "4b", "base")] == [
        "0.6b-q8", "1.7b-q8", "4b-q4", "1.7b-base-q4"]
    assert board.resolve("1.7b-q4") != board.resolve("1.7b-base-q4")
    for i, preset in enumerate(board.PRESETS, 1):
        assert board.resolve(str(i)) == board.resolve(preset.key.upper()) == preset
    with pytest.raises(ValueError):
        board.resolve("../unlisted.gguf")
    monkeypatch.setattr(board, "ss", lambda *a: "listener")
    monkeypatch.setattr(board, "current", lambda: board.PRESETS[1])
    monkeypatch.setattr(board, "get", lambda route: {"status": "ok"})
    monkeypatch.setattr(board, "switch", lambda *a: pytest.fail("unexpected restart"))
    ctl = board.Controller()
    assert ctl.select("2").alias == "Qwen3-1.7B"
    monkeypatch.setattr(board, "current", lambda: board.PRESETS[0])
    with pytest.raises(RuntimeError):
        ctl.verify()


def test_model_picker_navigation_is_not_a_switch(tmp_path, monkeypatch):
    import curses

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "agent_and_chat"))
    from n12_chat.terminal_window import Window

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(curses, "has_colors", lambda: False)
    monkeypatch.setenv("ESCDELAY", "100")
    for preset in (*board.PRESETS[:3], board.resolve("10"), board.resolve("27")):
        path = Path(preset.path)
        path.parent.mkdir(exist_ok=True, parents=True)
        path.touch()
    controller = SimpleNamespace(presets=board.PRESETS, active=board.PRESETS[1])

    def pick(*keys, width=80):
        screen = SimpleNamespace(getmaxyx=lambda: (10, width), erase=lambda: None,
                                 addstr=lambda *args: None, move=lambda *args: None,
                                 refresh=lambda: None, get_wch=iter(keys).__next__)
        return Window(screen).choose_model(controller)

    assert pick(curses.KEY_DOWN, "\n") == "4b-q4"
    assert pick("1", "\n", width=32) == "0.6b-q8"
    assert pick("1", "0", "\n") == "1.7b-branch-q4"
    assert pick("2", "7", "\n", width=32) == "1.7b-legacy-q4"
    assert pick("2", "8", "\n", curses.KEY_BACKSPACE, "7", "\n") == "1.7b-legacy-q4"
    assert pick("1", "0", "0", "\n", "q") is None
    assert pick("0", "1", "\n", "q") is None
    assert pick(curses.KEY_NPAGE, curses.KEY_NPAGE, "\n") == "1.7b-branch-q4"
    assert pick(curses.KEY_END, "\n") == "1.7b-legacy-q4"
    assert pick(curses.KEY_END, curses.KEY_HOME, "\n") == "0.6b-q8"
    assert pick("7", "\n", "\x1b") is None  # Missing weight, then cancel.
    assert pick(curses.KEY_UP, "q") is None
    assert pick("\r") is None  # Already active.


def test_rollback_on_load_failure_and_no_stop_for_missing_weight(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    previous, target = board.PRESETS[:2]
    for path in ("runtime/build/bin/llama-server", "orin/serve.sh", previous.path):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"GGUF")
        p.chmod(0o700)
    guard = SimpleNamespace(snapshot=lambda: {"tj": 42, "rpm": 1200, "swap_mib": 930}, check=lambda *a: None)
    monkeypatch.setitem(sys.modules, "orin", SimpleNamespace(guard=guard))
    monkeypatch.setattr(board, "ss", lambda *a: "")
    actions = []
    monkeypatch.setattr(board, "stop_idle", lambda p: actions.append(("stop", p)))

    def start(p, *args):
        actions.append(("launch", p))
        if p == target:
            raise RuntimeError("failed health check")

    monkeypatch.setattr(board, "launch", start)
    with pytest.raises(FileNotFoundError):
        board.switch(previous, target)
    assert not actions
    Path(target.path).parent.mkdir(parents=True)
    Path(target.path).write_bytes(b"GGUF")
    with pytest.raises(RuntimeError, match="Restored"):
        board.switch(previous, target)
    assert actions == [("stop", previous), ("launch", target), ("launch", previous)]


def test_large_model_waits_for_reclaim_and_checks_archived_weights(tmp_path, monkeypatch):
    import hashlib
    monkeypatch.chdir(tmp_path)
    target = board.resolve("13")
    path = Path(target.path)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"GGUF branch")
    manifest = Path("outputs/jetson-q8/freeze.json")
    manifest.parent.mkdir(parents=True)
    control = board.resolve("25")
    Path(control.path).write_bytes(b"GGUF reference")
    manifest.write_text(json.dumps({"models": {p.key: {
        "model": p.path, "model_sha256": hashlib.sha256(Path(p.path).read_bytes()).hexdigest()}
        for p in (target, control)}}))
    clock = SimpleNamespace(now=0)
    monkeypatch.setattr(board, "time", SimpleNamespace(
        monotonic=lambda: clock.now, sleep=lambda s: setattr(clock, "now", clock.now+s)))
    guard = SimpleNamespace(check=lambda *args: None, snapshot=lambda: {
        "available_mib": 6050 if clock.now >= 16 else 5900})
    messages = []
    board.wait_for_memory(target, guard, {}, messages.append)
    assert clock.now >= 16
    assert [m.split()[1] for m in messages if "Verifying" in m] == [target.key, control.key]
    clock.now = 0
    path.write_bytes(b"GGUF changed")
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        board.wait_for_memory(target, guard, {}, messages.append)


def test_large_model_times_out_without_starting_below_threshold(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = SimpleNamespace(now=0)
    monkeypatch.setattr(board, "time", SimpleNamespace(
        monotonic=lambda: clock.now, sleep=lambda s: setattr(clock, "now", clock.now+s)))
    guard = SimpleNamespace(check=lambda *args: None, snapshot=lambda: {"available_mib": 6010})
    monkeypatch.setattr(board.subprocess, "Popen", lambda *a, **kw: pytest.fail("unsafe launch"))
    with pytest.raises(RuntimeError, match=r"6010 MiB available, 6050 MiB required .*40 MiB short.*4b-branch-q4"):
        board.launch(board.resolve("13"), guard, {})


def test_recovery_after_swap_growth_still_rejects_unstable_hardware(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "runtime"))
    import guard
    monkeypatch.setattr(board.time, "sleep", lambda _: None)
    initial = dict(tj=46, cpu=45, gpu=45, rpm=1100, oc=[0,0,0], available_mib=3200, swap_mib=935)
    stable = dict(initial, available_mib=5208, swap_mib=1194)
    with pytest.raises(RuntimeError, match="Memory pressure"):
        guard.check(stable, initial)
    monkeypatch.setattr(guard, "snapshot", lambda: stable)
    recovered = board.recovery_baseline(guard, initial)
    guard.check(stable, recovered)
    assert initial["swap_mib"] == 935
    with pytest.raises(RuntimeError, match="Memory pressure"):
        guard.check(dict(stable, swap_mib=1451), recovered)
    for change in (dict(swap_mib=1195), dict(oc=[1,0,0]), dict(available_mib=640), dict(rpm=0)):
        monkeypatch.setattr(guard, "snapshot", iter([stable,dict(stable, **change)]).__next__)
        with pytest.raises(RuntimeError):
            board.recovery_baseline(guard, initial)


def test_busy_slot_blocks_termination(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(board, "PID", tmp_path / "server.pid")
    board.PID.write_text("123")
    monkeypatch.setattr(os, "pidfd_open", lambda pid: os.open(os.devnull, os.O_RDONLY), raising=False)
    monkeypatch.setattr(board.signal, "pidfd_send_signal", lambda *a: pytest.fail("busy"), raising=False)
    monkeypatch.setattr(board, "owned", lambda *a: None)
    monkeypatch.setattr(board, "current", lambda: board.PRESETS[0])
    monkeypatch.setattr(board, "get", lambda path: [{"is_processing": True}])
    with pytest.raises(RuntimeError, match="busy"):
        board.stop_idle(board.PRESETS[0])


def test_new_pid_only_published_for_verified_model(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    board.PID.parent.mkdir()
    board.PID.write_text("123")
    target = board.PRESETS[1]
    guard = SimpleNamespace(snapshot=lambda: {"available_mib": 5000}, check=lambda *args: None)
    stopped = []

    def fake_server(cmd, **options):
        assert options["env"]["MODEL_PATH"] == target.path
        assert options["env"]["ALIAS"] == target.alias
        return SimpleNamespace(pid=456, poll=lambda: None, terminate=lambda: stopped.append(456),
                               wait=lambda timeout: None)

    monkeypatch.setattr(board.subprocess, "Popen", fake_server)
    monkeypatch.setattr(board, "ss", lambda flag, _: "pid=456," if flag == "-Hlnpt" else "")
    monkeypatch.setattr(board, "get", lambda route: {"status": "ok"})
    monkeypatch.setattr(board, "current", lambda: board.PRESETS[0])
    with pytest.raises(RuntimeError, match="do not match"):
        board.launch(target, guard, {})
    assert stopped == [456] and board.PID.read_text() == "123"
    monkeypatch.setattr(board, "current", lambda: target)
    board.launch(target, guard, {})
    assert stopped == [456] and board.PID.read_text().strip() == "456"
