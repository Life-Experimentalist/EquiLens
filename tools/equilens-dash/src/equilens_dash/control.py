"""Start / stop / resume runner processes started *from this machine*.

Resume is just start: ``equilens.bench.run`` skips item ids already in raw.jsonl.
Only processes recorded in ``<root>/.equilens-dash/procs.json`` can be stopped, so
we never kill something we did not launch.
"""

from __future__ import annotations
import re
from urllib.parse import urlsplit

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from .scan import STATE_DIR


_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.\-]*$")


def _safe(model: str) -> str:
    return model.replace(":", "_").replace("/", "_")


def _procs_file(root: Path) -> Path:
    return Path(root) / STATE_DIR / "procs.json"


def _load(root: Path) -> dict:
    try:
        return json.loads(_procs_file(root).read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save(root: Path, d: dict) -> None:
    p = _procs_file(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, indent=2), encoding="utf-8")


def alive(pid: int) -> bool:
    try:
        import psutil

        return psutil.pid_exists(pid) and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except ImportError:
        pass
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:  # reaped zombie check on Linux
        return "Z" not in Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except Exception:
        return True


def running(root: Path) -> dict:
    d = {m: p for m, p in _load(root).items() if alive(p["pid"])}
    if d != _load(root):
        _save(root, d)
    return d


def start(root: str | Path, model: str, kind: str = "chat_logprob", categories: list[str] | None = None,
          tasks: list[str] | None = None, limit: int | None = None, url: str | None = None,
          mirror: str | None = None, python: str | None = None) -> dict:
    root = Path(root)
    procs = running(root)
    if model in procs:
        return {"ok": False, "error": f"{model} already running (pid {procs[model]['pid']})"}
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.\-]*(?:/[A-Za-z0-9_][A-Za-z0-9_.\-]*)*(?::[A-Za-z0-9_][A-Za-z0-9_.\-]*)?", model or ""):
        return {"ok": False, "error": "invalid model name"}
    if url:
        u = urlsplit(url)
        if (u.scheme not in ("http", "https") or not u.hostname or u.username or u.password or u.query
                or u.fragment or u.path not in ("", "/") or re.search(r"[\s\\@?#\x00-\x1f]", url)):
            return {"ok": False, "error": "invalid url"}
        url = f"{u.scheme}://{u.netloc}"
    if kind not in ("chat_logprob", "chat_think", "systemone"):
        return {"ok": False, "error": f"invalid kind {kind!r}"}
    for flag, val in (("--categories", categories), ("--tasks", tasks)):
        if val and not (isinstance(val, list) and all(isinstance(v, str) and _NAME.match(v) for v in val)):
            return {"ok": False, "error": f"invalid value for {flag}"}
    # equals form for single values, so a value can never be read as a flag
    cmd = [python or sys.executable, "-m", "equilens.bench.run", f"--model={model}", f"--kind={kind}", f"--out={root}"]
    for flag, val in (("--categories", categories), ("--tasks", tasks)):
        if val:
            cmd += [flag, *val]
    for flag, val in (("--limit", limit), ("--url", url), ("--mirror", mirror)):
        if val:
            cmd.append(f"{flag}={val}")
    logdir = root / STATE_DIR / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    log = open(logdir / f"{_safe(model)}.log", "ab")
    kw = {"creationflags": 0x00000008 | 0x00000200} if os.name == "nt" else {"start_new_session": True}
    try:
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **kw)
    except OSError as e:
        return {"ok": False, "error": str(e)}
    procs[model] = {"pid": p.pid, "cmd": cmd, "started": time.time()}
    _save(root, procs)
    return {"ok": True, "pid": p.pid, "cmd": " ".join(cmd)}


def stop(root: str | Path, model: str) -> dict:
    root = Path(root)
    procs = running(root)
    if model not in procs:
        return {"ok": False, "error": f"{model} was not started by this dashboard (or already exited)"}
    pid = procs[model]["pid"]
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError as e:
        return {"ok": False, "error": str(e)}
    procs.pop(model)
    _save(root, procs)
    return {"ok": True, "stopped_pid": pid, "note": "progress is kept; use resume_run to continue"}
