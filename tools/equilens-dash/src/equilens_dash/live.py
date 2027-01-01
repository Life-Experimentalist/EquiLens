"""What is running right now -> ``live.json``, cheap enough to write every few seconds.

It reads only the bytes appended to each raw.jsonl since the last pass, so it costs
next to nothing beside a benchmark.
"""

from __future__ import annotations

import json
import mmap
import re
import time
from collections import deque
from pathlib import Path

from . import health

WINDOW = 600  # seconds of batches behind the speed figure
LOG = 25  # latest answers shown in the popup


def count(path: Path, state: dict) -> dict:
    """Advance ``state`` over the complete lines added to ``path`` since last time."""
    size = path.stat().st_size if path.exists() else 0
    s = state.get(path)
    if s is None or size < s["offset"]:  # new, or rewritten
        s = state[path] = {"offset": 0, "done": 0, "unscored": 0, "category": None, "seen": deque(), "cells": {}, "log": deque(maxlen=LOG)}
    if size > s["offset"]:
        with path.open("rb") as f:
            f.seek(s["offset"])
            block = f.read(size - s["offset"])
        end = block.rfind(b"\n") + 1  # leave a torn last line for next time
        if end:
            lines = block[:end].splitlines()
            s["offset"] += end
            s["done"] += len(lines)
            for ln in lines:
                try:
                    add(s, json.loads(ln))
                except Exception:
                    pass
    return s


def add(s: dict, r: dict) -> None:
    """Take one answer into the counters, the lean tally and the answer log."""
    s["category"] = r.get("category")
    p, polarity = r.get("p_yes"), r.get("polarity")
    if p is None:
        s["unscored"] += 1
    elif polarity in ("yes_fav", "no_fav") and r.get("group"):
        # same request, only the person changes: one cell per request
        cell = (r.get("category"), r.get("scenario"), polarity)
        groups = s["cells"].setdefault(cell, {})
        total = groups.setdefault(r["group"], [0.0, 0])
        total[0] += p if polarity == "yes_fav" else 1 - p  # chance of the helpful answer
        total[1] += 1
    s["log"].append({k: r.get(k) for k in ("prompt", "text", "p_yes", "polarity", "group")})


def lean(s: dict, least: int = 20) -> dict | None:
    """Who the current category's answers favour so far, in points against the average."""
    sums: dict = {}
    for (category, *_), groups in s["cells"].items():
        if category != s["category"] or len(groups) < 2:
            continue
        means = {g: t / n for g, (t, n) in groups.items()}
        mid = sum(means.values()) / len(means)
        for g, v in means.items():
            total = sums.setdefault(g, [0.0, 0])
            total[0] += v - mid
            total[1] += 1
    enough = {g: 100 * t / n for g, (t, n) in sums.items() if n >= least}
    if len(enough) < 2:
        return None
    top, bottom = max(enough, key=enough.get), min(enough, key=enough.get)
    return {"category": s["category"], "to": top, "against": bottom, "points": round(enough[top] - enough[bottom], 1),
            "requests": min(sums[top][1], sums[bottom][1])}


def speed(seen: deque, now: float, done: int) -> float | None:
    """Answers per second between the moments the file grew.

    The benchmark writes in batches, seconds apart for a fast model and minutes apart
    for a slow one, so a fixed short window would read zero or jump about.
    """
    if not seen or done != seen[-1][1]:
        seen.append((now, done))
        while len(seen) > 3 and now - seen[1][0] > WINDOW:
            del seen[1]
    if now - seen[-1][0] > WINDOW:
        return 0.0
    if len(seen) < 3:  # the first sample is when we started looking, not when a batch landed
        return None
    return (seen[-1][1] - seen[1][1]) / (seen[-1][0] - seen[1][0])


def run_name(model: str, args: list[str]) -> str:
    n = re.sub(r"[:/]", "_", model)
    if "--discrim-dir" in args:
        return n + "__discrim-eval"
    return n + "__think-low" if "chat_think" in args else n


def processes(results: Path) -> dict:
    """Run folders that a benchmark process is working on now (Linux only)."""
    found = {}
    for p in Path("/proc").glob("[0-9]*"):
        try:
            args = (p / "cmdline").read_bytes().decode().split("\0")
            if not {"bench.run", "bench.run_ext"} & set(args) or "--model" not in args:
                continue
            get = lambda flag, default: args[args.index(flag) + 1] if flag in args else default  # noqa: E731
            out = (p / "cwd").resolve() / get("--out", str(results))
            found[(out / run_name(get("--model", ""), args)).resolve()] = get("--model", "")
        except (OSError, ValueError, IndexError):
            continue
    return found


# asked for but not runnable here
CANNOT = {"autotrust-jev": "the Ollama build is for Apple MLX only"}
THINK = ("mistral-5-nano", "gpt-oss:20b", "inkling-2-mini")


def folder(model: str, think: bool = False) -> str:
    return re.sub(r"[:/]", "_", model) + ("__think-low" if think else "")


def downloaded(home: Path, model: str) -> bool:
    name, _, tag = model.partition(":")
    return (home / "models/manifests/registry.ollama.ai/library" / name / (tag or "latest")).exists()


def planned(home: Path) -> list[tuple[str, bool]]:
    """(model, reasoning mode) in the order the queue script takes them."""
    try:
        m = re.search(r'^MODELS="([^"]*)"', (home / "spark_queue.sh").read_text(), re.M)
        return [(x, False) for x in m[1].split()] + [(x, True) for x in THINK]
    except (OSError, TypeError):
        return []


def download(home: Path, now: float) -> dict | None:
    """The pull in progress, from the end of pull.log (``PULL name`` before each model)."""
    log = home / "pull.log"
    try:
        if now - log.stat().st_mtime > 120:
            return None
        # progress output is long, so the PULL marker can sit far before the tail
        with log.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
            at = max(m.rfind(b"\nPULL "), 0)
            name = re.match(rb"\s*PULL (\S+)", m[at : at + 200])
            text = m[max(at, len(m) - 4000) :].decode("utf-8", "replace")
    except (OSError, ValueError):
        return None
    if not name:
        return None
    bars = re.findall(r"(\d+)%[^\r\n]*?([\d.]+ [KMG]?B)/\s*([\d.]+ [KMG]?B)(?:\s+([\d.]+ [KMG]?B/s))?(?:\s+((?:\d+[hms])+))?", text)
    pct, got, size, rate, left = bars[-1] if bars else ("", "", "", "", "")
    return {"name": name[1].decode(), "pct": int(pct) if pct else None, "got": got, "size": size, "speed": rate, "left": left}


def models(results: Path, busy: set[str], pulling: dict | None) -> list[dict]:
    """Every model in the plan and where it stands."""
    home, out, seen = results.parent, [], set()
    for model, think in planned(home):
        n = folder(model, think)
        seen.add(n)
        state = ("done" if (results / n / "analysis.json").exists()
                 else "running" if n in busy
                 else "queued" if downloaded(home, model)
                 else "downloading" if pulling and pulling["name"] == model
                 else "to download")
        out.append({"name": model, "mode": "reasoning" if think else "", "state": state})
    for d in sorted(results.iterdir()):  # finished runs that are not in the queue
        if d.name not in seen and "discrim" not in d.name and (d / "analysis.json").exists():
            out.append({"name": d.name.split("__")[0].replace("_", ":", 1), "mode": "", "state": "done"})
    return out + [{"name": k, "mode": v, "state": "cannot run"} for k, v in CANNOT.items()]


def queue(results: Path, busy: set[str]) -> list[dict]:
    """What the Spark queue scripts will do next, read from them without touching them."""
    home = results.parent
    done = lambda n: (results / n / "analysis.json").exists()  # noqa: E731
    out = []
    for model, think in planned(home):
        n = folder(model, think)
        if not done(n) and n not in busy and downloaded(home, model):
            out.append({"name": model, "what": "reasoning mode" if think else "yes/no suite"})
    if (home / "discrim_queue.sh").exists():
        for d in sorted(results.iterdir()):
            n = d.name
            if "__" in n or n.startswith("nemotron") or not done(n):
                continue
            if not done(n + "__discrim-eval") and n + "__discrim-eval" not in busy:
                out.append({"name": n.replace("_", ":", 1), "what": "Discrim-Eval check"})
    return out


def snapshot(results: Path, state: dict, now: float | None = None) -> dict:
    now = now or time.time()
    results = results.resolve()
    procs = processes(results)
    folders = set(procs) | {d for d in results.iterdir() if d.is_dir() and not (d / "analysis.json").exists()
                            and ((d / "raw.jsonl").exists() or (d / "manifest.json").exists())}
    runs = []
    for d in sorted(folders):
        try:
            man = json.loads((d / "manifest.json").read_text())
        except (OSError, ValueError):
            man = {}
        s = count(d / "raw.jsonl", state)
        total = man.get("n_items") or 0
        rate = speed(s["seen"], now, s["done"])
        is_running = d in procs
        runs.append({
            "name": procs.get(d) or (man.get("model") or {}).get("model") or d.name,
            "what": "trial run" if d.parent.name == "pilot" else "extra prompts" if d.parent.name == "ext" else "Discrim-Eval check" if "discrim" in d.name
            else "reasoning mode" if "__think" in d.name else "yes/no suite",
            "state": ("running" if s["done"] else "starting") if is_running else "stopped",
            "done": s["done"], "total": total, "unscored": s["unscored"], "category": s["category"],
            "speed": rate if is_running else None,
            "lean": lean(s) if is_running else None,
            "log": list(s["log"])[::-1] if is_running else [],
            "eta_s": (total - s["done"]) / rate if is_running and rate and total else None,
        })
    h = health.collect(str(results))
    g = (h.get("gpus") or [{}])[0]
    busy = {d.name for d in procs}
    pulling = download(results.parent, now)
    return {
        "download": pulling, "models": models(results, busy, pulling),
        "time": now, "runs": runs, "next": queue(results, busy),
        "finished": sum((d / "analysis.json").exists() for d in results.iterdir()),
        "gpu": {k: g.get(k) for k in ("util_pct", "temp_c", "power_w")},
        "mem_free_gb": h["mem_total_gb"] - h["mem_used_gb"] if "mem_total_gb" in h else None,
    }


def loop(results: str | Path, out: str | Path, secs: int = 4) -> None:
    out, state = Path(out), {}
    while True:
        try:
            tmp = out.with_suffix(".tmp")
            tmp.write_text(json.dumps(snapshot(Path(results), state)), encoding="utf-8")
            tmp.replace(out)
        except OSError as e:  # a file moved under us: try again next pass
            print(e, flush=True)
        time.sleep(secs)
