"""Read run folders written by ``equilens.bench.run`` and turn them into a plain dict.

A run folder holds ``manifest.json``, ``raw.jsonl`` (one scored item per line) and,
once finished, ``analysis.json``. Nothing here talks to the runner: it only reads
files, so it works on a laptop that just receives copies of the results.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

STATE_DIR = ".equilens-dash"
LIVE_SECS = 180  # raw.jsonl touched within this window counts as running
SPEED_WINDOW = 900  # seconds of history used for the speed estimate
HISTORY_KEEP = 400


def _load(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _count(raw: Path) -> tuple[int, int, str | None]:
    """(scored lines, unscored lines, last category) without parsing every row."""
    n = bad = 0
    last = None
    with raw.open("rb") as f:
        for ln in f:
            if not ln.endswith(b"\n"):
                continue  # torn last line
            n += 1
            if b'"p_yes": null' in ln:
                bad += 1
            last = ln
    cat = None
    if last:
        try:
            cat = json.loads(last).get("category")
        except Exception:
            pass
    return n, bad, cat


def _parse_ts(s: str | None) -> float | None:
    try:
        return datetime.fromisoformat(s).timestamp() if s else None
    except Exception:
        # runner uses %z without a colon, e.g. +0000
        try:
            return datetime.strptime(s, "%Y-%m-%dT%H:%M:%S%z").timestamp()
        except Exception:
            return None


def find_runs(root: Path) -> list[Path]:
    root = Path(root)
    out = []
    for p in sorted(root.rglob("*")):
        if p.is_dir() and STATE_DIR not in p.parts and ((p / "manifest.json").exists() or (p / "raw.jsonl").exists()):
            out.append(p)
    return out


def _history(root: Path) -> dict:
    return _load(Path(root) / STATE_DIR / "history.json") or {}


def _save_history(root: Path, hist: dict) -> None:
    d = Path(root) / STATE_DIR
    d.mkdir(parents=True, exist_ok=True)
    (d / "history.json").write_text(json.dumps(hist), encoding="utf-8")


def _speed(points: list[list[float]], now: float) -> float | None:
    pts = [p for p in points if now - p[0] <= SPEED_WINDOW]
    if len(pts) >= 2 and pts[-1][0] > pts[0][0] and pts[-1][1] >= pts[0][1]:
        return (pts[-1][1] - pts[0][1]) / (pts[-1][0] - pts[0][0])
    return None


def log_tail(root: Path, name: str, n: int = 12) -> list[str]:
    p = Path(root) / STATE_DIR / "logs" / f"{name}.log"
    if not p.exists():
        return []
    try:
        return p.read_text(encoding="utf-8", errors="replace").splitlines()[-n:]
    except Exception:
        return []


def scan(root: str | Path, record: bool = True) -> dict:
    root = Path(root)
    now = time.time()
    hist = _history(root)
    runs = []
    for d in find_runs(root):
        man = _load(d / "manifest.json") or {}
        raw = d / "raw.jsonl"
        n, bad, cat = _count(raw) if raw.exists() else (0, 0, None)
        total = man.get("n_items") or 0
        mtime = raw.stat().st_mtime if raw.exists() else None
        finished = (d / "analysis.json").exists() and total and n >= total
        key = str(d.relative_to(root))
        pts = hist.get(key, [])
        if record and (not pts or pts[-1][1] != n or now - pts[-1][0] > 60):
            pts.append([round(now, 1), n])
            hist[key] = pts[-HISTORY_KEEP:]
        speed = _speed(pts, now)
        started = _parse_ts(man.get("started"))
        if speed is None and started and mtime and n and mtime > started:
            speed = n / (mtime - started)  # rough fallback before history exists
        age = (now - mtime) if mtime else None
        if finished:
            state = "done"
        elif age is not None and age <= LIVE_SECS:
            state = "running"
        elif n:
            state = "stalled"
        else:
            state = "waiting"
        remaining = max(total - n, 0)
        eta = remaining / speed if (state == "running" and speed) else None
        runs.append({
            "id": key, "name": ((man.get("model") or {}).get("model") or d.name) + (" · Discrim-Eval" if man.get("suite") else ""),
            "suite": man.get("suite"),
            "kind": man.get("kind"), "host": man.get("host"), "suite_version": man.get("suite_version"),
            "state": state, "done": n, "total": total, "pct": (100 * n / total) if total else 0,
            "unscored": bad, "unscored_pct": (100 * bad / n) if n else 0,
            "speed": speed, "trend": pts[-60:], "eta_s": eta, "age_s": age, "started": man.get("started"),
            "category": cat, "categories": man.get("categories"),
            "ollama": (man.get("model") or {}).get("ollama_version"),
            "log": log_tail(root, d.name), "analysis": _load(d / "analysis.json"),
        })
    if record:
        _save_history(root, hist)
    return {"generated": now, "root": str(root), "runs": runs, "health": _load(root / "health.json")}


def summarize(data: dict) -> str:
    lines = []
    for r in data["runs"]:
        eta = f", ETA {fmt_dur(r['eta_s'])}" if r["eta_s"] else ""
        sp = f", {r['speed']:.1f}/s" if r["speed"] else ""
        er = f", {r['unscored']} unscored" if r["unscored"] else ""
        lines.append(f"{r['name']}: {r['state']} {r['done']}/{r['total']} ({r['pct']:.1f}%){sp}{eta}{er}")
    return "\n".join(lines) or "no runs found"


def fmt_dur(s: float | None) -> str:
    if s is None:
        return "-"
    s = int(s)
    h, m = divmod(s // 60, 60)
    return f"{h}h {m:02d}m" if h else f"{m}m {s % 60:02d}s"
