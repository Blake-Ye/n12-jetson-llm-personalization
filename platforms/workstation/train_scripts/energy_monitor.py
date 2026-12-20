"""GPU selection and 2 Hz nvidia-smi power/energy logger with exact phase boundary sampling."""

from __future__ import annotations

import json
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any


def compute_net_dynamic_energy_j(
    energy_j: float,
    duration_s: float,
    idle_avg_power_w: float,
) -> float:
    """Return idle-subtracted dynamic energy in Joules, clamped to >= 0.0."""
    return round(max(0.0, float(energy_j) - float(idle_avg_power_w) * float(duration_s)), 2)


def query_gpu_info(gpu_index: int) -> tuple[str, dict[str, Any]]:
    """Query nvidia-smi for a specific physical GPU index and return (name, info)."""
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(gpu_index),
            "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    )
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        info = {
            "index": int(parts[0]),
            "name": parts[1],
            "mem_used_mib": float(parts[2]),
            "mem_total_mib": float(parts[3]),
            "util_pct": float(parts[4]) if parts[4] not in ("N/A", "[N/A]", "") else 0.0,
            "power_w": float(parts[5]) if parts[5] not in ("N/A", "[N/A]", "") else 0.0,
        }
        return info["name"], info
    raise RuntimeError(f"GPU {gpu_index} not detected by nvidia-smi.")


def select_best_gpu(prefer_name: str | None = None) -> tuple[int, str, dict[str, Any]]:
    """Query nvidia-smi and pick the GPU with the lowest used VRAM (or matching prefer_name)."""
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    )
    gpus: list[dict[str, Any]] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        gpus.append(
            {
                "index": int(parts[0]),
                "name": parts[1],
                "mem_used_mib": float(parts[2]),
                "mem_total_mib": float(parts[3]),
                "util_pct": float(parts[4]),
                "power_w": float(parts[5]) if parts[5] not in ("N/A", "[N/A]", "") else 0.0,
            }
        )
    if not gpus:
        raise RuntimeError("No NVIDIA GPUs detected by nvidia-smi.")

    candidates = gpus
    if prefer_name:
        matched = [g for g in gpus if prefer_name.lower() in g["name"].lower()]
        if matched:
            candidates = matched

    # Pick lowest used VRAM, breaking ties by highest free VRAM
    best = min(candidates, key=lambda g: (g["mem_used_mib"], -(g["mem_total_mib"] - g["mem_used_mib"])))
    return best["index"], best["name"], best


@dataclass
class GpuEnergyMonitor:
    """Background 2 Hz nvidia-smi sampler with boundary-exact per-phase trapezoidal integration."""

    gpu_index: int
    sample_interval_s: float = 0.5
    sample_log_path: Path | None = None
    _phase: str = field(default="init", init=False)
    _stop: threading.Event = field(default_factory=threading.Event, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    _poll_lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    _thread: threading.Thread | None = field(default=None, init=False)
    _log_fh: IO[str] | None = field(default=None, init=False)
    _samples: list[dict[str, Any]] = field(default_factory=list, init=False)
    _start_t: float = field(default=0.0, init=False)
    _cumulative_j: float = field(default=0.0, init=False)
    _last_power_w: float = field(default=0.0, init=False)

    def _poll_once(self, phase: str | None = None) -> dict[str, Any] | None:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    str(self.gpu_index),
                    "--query-gpu=power.draw,utilization.gpu,memory.used,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=5,
            ).strip()
            parts = [p.strip() for p in out.split(",")]
            if len(parts) < 4:
                return None
            now = time.monotonic()
            if phase is None:
                with self._lock:
                    phase = self._phase
            return {
                "ts_unix": round(time.time(), 3),
                "elapsed_s": round(now - self._start_t, 3),
                "mono_t": now,
                "phase": phase,
                "power_w": float(parts[0]),
                "gpu_util_pct": float(parts[1]),
                "mem_used_mib": float(parts[2]),
                "temp_c": float(parts[3]),
            }
        except Exception:
            return None

    def _fallback_boundary_sample_locked(self, phase: str) -> dict[str, Any] | None:
        """Synthesize a boundary sample from the last valid sample if nvidia-smi transiently fails."""
        if not self._samples:
            return None
        last = self._samples[-1]
        now = time.monotonic()
        return {
            "ts_unix": round(time.time(), 3),
            "elapsed_s": round(now - self._start_t, 3),
            "mono_t": now,
            "phase": phase,
            "power_w": float(last["power_w"]),
            "gpu_util_pct": float(last.get("gpu_util_pct", 0.0)),
            "mem_used_mib": float(last["mem_used_mib"]),
            "temp_c": float(last["temp_c"]),
        }

    def _record_sample_locked(self, sample: dict[str, Any]) -> None:
        if self._samples:
            prev = self._samples[-1]
            dt = sample["mono_t"] - prev["mono_t"]
            if dt > 0:
                self._cumulative_j += 0.5 * (prev["power_w"] + sample["power_w"]) * dt
        self._last_power_w = sample["power_w"]
        self._samples.append(sample)
        if self._log_fh is not None and not self._log_fh.closed:
            record = {k: v for k, v in sample.items() if k != "mono_t"}
            record["cumulative_energy_j"] = round(self._cumulative_j, 3)
            self._log_fh.write(json.dumps(record) + "\n")
            self._log_fh.flush()

    def _run(self) -> None:
        while not self._stop.wait(self.sample_interval_s):
            with self._poll_lock:
                if self._stop.is_set():
                    break
                sample = self._poll_once()
                if sample is not None:
                    with self._lock:
                        self._record_sample_locked(sample)

    def start(self, phase: str = "init") -> None:
        with self._poll_lock:
            with self._lock:
                self._start_t = time.monotonic()
                self._phase = phase
                self._samples = []
                self._cumulative_j = 0.0
                self._last_power_w = 0.0
                self._stop.clear()
                if self.sample_log_path is not None:
                    self.sample_log_path.parent.mkdir(parents=True, exist_ok=True)
                    self._log_fh = self.sample_log_path.open("w", encoding="utf-8")
            initial = self._poll_once(phase=phase)
            if initial is not None:
                with self._lock:
                    self._record_sample_locked(initial)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def set_phase(self, phase: str) -> None:
        """Transition to a new phase, recording an immediate boundary sample for both phases."""
        with self._poll_lock:
            with self._lock:
                old_phase = self._phase
                if phase == old_phase:
                    return
            sample = self._poll_once(phase=old_phase)
            with self._lock:
                if sample is None:
                    sample = self._fallback_boundary_sample_locked(old_phase)
                if sample is not None:
                    closing = dict(sample)
                    closing["phase"] = old_phase
                    opening = dict(sample)
                    opening["phase"] = phase
                    self._record_sample_locked(closing)
                    self._record_sample_locked(opening)
                self._phase = phase

    def current_stats(self) -> dict[str, float]:
        with self._lock:
            return {
                "elapsed_s": round(time.monotonic() - self._start_t, 2),
                "power_w": round(self._last_power_w, 2),
                "cumulative_energy_j": round(self._cumulative_j, 2),
                "cumulative_energy_wh": round(self._cumulative_j / 3600.0, 5),
            }

    def stop(self) -> dict[str, Any]:
        """Stop background polling, record a final boundary sample, and return the summary."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        with self._poll_lock:
            with self._lock:
                cur_phase = self._phase
            sample = self._poll_once(phase=cur_phase)
            with self._lock:
                if sample is None:
                    sample = self._fallback_boundary_sample_locked(cur_phase)
                if sample is not None:
                    sample["phase"] = cur_phase
                    self._record_sample_locked(sample)
                if self._log_fh is not None and not self._log_fh.closed:
                    self._log_fh.close()
                self._log_fh = None
        return self.summarize()

    def summarize(self, idle_avg_power_w: float | None = None) -> dict[str, Any]:
        """Compute gross and idle-subtracted net dynamic energy per phase and overall.

        Integrates strictly across adjacent same-phase sample pairs so non-contiguous phases
        (e.g. ``train -> val_eval -> train``) never double-count intervening intervals, and
        paired with boundary sampling in ``start()``/``set_phase()``/``stop()`` guarantees
        zero dropped inter-phase energy and non-zero energy for short phases.
        """
        with self._lock:
            samples = list(self._samples)
        if not samples:
            return {
                "gpu_index": self.gpu_index,
                "sample_count": 0,
                "total_energy_j": 0.0,
                "idle_avg_power_w": round(float(idle_avg_power_w), 2) if idle_avg_power_w is not None else None,
                "phases": {},
            }

        overall_dur = 0.0
        overall_e_j = 0.0
        phase_rows: dict[str, list[dict[str, Any]]] = {}
        phase_dur: dict[str, float] = {}
        phase_e_j: dict[str, float] = {}

        for s in samples:
            ph = s["phase"]
            phase_rows.setdefault(ph, []).append(s)
            phase_dur.setdefault(ph, 0.0)
            phase_e_j.setdefault(ph, 0.0)

        for i in range(len(samples) - 1):
            a = samples[i]
            b = samples[i + 1]
            dt = b["mono_t"] - a["mono_t"]
            if dt <= 0:
                continue
            de = 0.5 * (a["power_w"] + b["power_w"]) * dt
            overall_dur += dt
            overall_e_j += de
            if a["phase"] == b["phase"]:
                ph = a["phase"]
                phase_dur[ph] += dt
                phase_e_j[ph] += de

        if idle_avg_power_w is not None:
            resolved_idle_w: float | None = float(idle_avg_power_w)
        elif "idle_baseline" in phase_rows:
            idle_powers = [r["power_w"] for r in phase_rows["idle_baseline"]]
            resolved_idle_w = sum(idle_powers) / len(idle_powers)
        else:
            resolved_idle_w = None

        def _build_agg(rows: list[dict[str, Any]], dur: float, e_j: float) -> dict[str, Any]:
            powers = [r["power_w"] for r in rows]
            mems = [r["mem_used_mib"] for r in rows]
            temps = [r["temp_c"] for r in rows]
            net_j = (
                compute_net_dynamic_energy_j(e_j, dur, resolved_idle_w)
                if resolved_idle_w is not None
                else None
            )
            net_wh = round(net_j / 3600.0, 5) if net_j is not None else None
            return {
                "samples": len(rows),
                "duration_s": round(dur, 2),
                "energy_j": round(e_j, 2),
                "energy_wh": round(e_j / 3600.0, 5),
                "energy_kwh": round(e_j / 3_600_000.0, 7),
                "net_dynamic_energy_j": net_j,
                "net_dynamic_energy_wh": net_wh,
                "avg_power_w": round(sum(powers) / len(powers), 2),
                "min_power_w": round(min(powers), 2),
                "peak_power_w": round(max(powers), 2),
                "peak_mem_mib": round(max(mems), 1),
                "peak_temp_c": round(max(temps), 1),
            }

        return {
            "gpu_index": self.gpu_index,
            "sample_interval_s": self.sample_interval_s,
            "idle_avg_power_w": round(resolved_idle_w, 2) if resolved_idle_w is not None else None,
            "overall": _build_agg(samples, overall_dur, overall_e_j),
            "phases": {
                ph: _build_agg(rows, phase_dur[ph], phase_e_j[ph])
                for ph, rows in phase_rows.items()
            },
        }
