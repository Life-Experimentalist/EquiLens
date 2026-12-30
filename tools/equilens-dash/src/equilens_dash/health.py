"""Machine health snapshot -> ``health.json`` in the results root.

Run it on the box that does the work (e.g. the Spark) and let your sync copy the
file to the laptop with the results:  ``equilens-dash health results --loop 30``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path


def collect(path: str = ".") -> dict:
    h: dict = {"time": time.time(), "host": os.uname().nodename if hasattr(os, "uname") else os.environ.get("COMPUTERNAME")}
    try:
        import psutil

        h["cpu_pct"] = psutil.cpu_percent(interval=0.5)
        vm = psutil.virtual_memory()
        h["mem_pct"], h["mem_used_gb"], h["mem_total_gb"] = vm.percent, vm.used / 2**30, vm.total / 2**30
        t = getattr(psutil, "sensors_temperatures", lambda: {})()
        temps = [x.current for v in t.values() for x in v]
        if temps:
            h["cpu_temp_c"] = max(temps)
    except ImportError:
        if hasattr(os, "getloadavg"):
            h["load1"] = os.getloadavg()[0]
    du = shutil.disk_usage(path)
    h["disk_pct"], h["disk_free_gb"] = 100 * du.used / du.total, du.free / 2**30
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                 "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
            gpus = []
            for ln in out.strip().splitlines():
                p = [x.strip() for x in ln.split(",")]
                num = lambda s: float(s) if s.replace(".", "", 1).isdigit() else None  # noqa: E731
                gpus.append({"name": p[0], "util_pct": num(p[1]), "mem_used_mb": num(p[2]),
                             "mem_total_mb": num(p[3]), "temp_c": num(p[4]), "power_w": num(p[5])})
            h["gpus"] = gpus
        except Exception:
            pass
    return h


def write(root: str | Path) -> dict:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    h = collect(str(root))
    tmp = root / "health.json.tmp"
    tmp.write_text(json.dumps(h), encoding="utf-8")
    tmp.replace(root / "health.json")
    return h
