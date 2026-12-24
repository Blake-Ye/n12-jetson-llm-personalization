"""Read-only Orin checks. Stop only the experiment process group on a failed check."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


# Read memory, fan, thermal zones and overcurrent counters together for each guard check.
def snapshot():
    zones = {p.read_text().strip(): p.with_name("temp") for p in Path("/sys/class/thermal").glob("thermal_zone*/type")}
    sensors = {p.read_text().strip(): p.parent for p in Path("/sys/class/hwmon").glob("hwmon*/name")}
    mem = {s.split(":")[0]: int(s.split()[1])//1024 for s in Path("/proc/meminfo").read_text().splitlines()}
    return dict(time=time.time(), available_mib=mem["MemAvailable"], swap_mib=mem["SwapTotal"]-mem["SwapFree"],
                rpm=int((sensors["pwm_tach"]/"rpm").read_text()),
                oc=[int((sensors["soctherm_oc"]/f"oc{i}_event_cnt").read_text()) for i in (1,2,3)],
                **{k: int(zones[k+"-thermal"].read_text())/1000 for k in ("cpu","gpu","tj")})


def check(s, initial):
    # Temperatures and free memory use absolute limits. Swap growth and new
    # overcurrent events are measured relative to the start of this run.
    if not all(0 < s[k] < 70 for k in ("cpu","gpu","tj")):
        raise RuntimeError("Temperature outside experiment bounds")
    if s["available_mib"] < 650 or s["swap_mib"] > initial["swap_mib"]+256:
        raise RuntimeError("Memory pressure")
    if s["oc"] != initial["oc"] or (s["tj"] >= 55 and s["rpm"] <= 0):
        raise RuntimeError("Overcurrent event or missing fan rotation")


def main():
    first = snapshot()
    check(first, first)
    print(json.dumps(first), flush=True)
    if len(sys.argv) == 1:
        return
    # A separate process group lets cleanup target only the command and its children.
    child = subprocess.Popen(sys.argv[1:], start_new_session=True, stdout=sys.stderr)
    try:
        while child.poll() is None:
            s = snapshot()
            print(json.dumps(s), flush=True)
            check(s, first)
            time.sleep(2)
        sys.exit(child.returncode)
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            child.wait()


if __name__ == "__main__":
    main()
