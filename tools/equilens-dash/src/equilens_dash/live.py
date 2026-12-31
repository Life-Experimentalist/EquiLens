"""What is running right now -> ``live.json``, cheap enough to write every few seconds.

It reads only the bytes appended to each raw.jsonl since the last pass, so it costs
next to nothing beside a benchmark.
"""

from __future__ import annotations

import json
import re
import time
from collections import deque
from pathlib import Path

from . import health

WINDOW = 600  # seconds of batches behind the speed figure


def count(path: Path, state: dict) -> dict:
    """Advance ``state`` over the complete lines added to ``path`` since last time."""
    size = path.stat().st_size if path.exists() else 0
    s = state.get(path)
    if s is None or size < s["offset"]:  # new, or rewritten
        s = state[path] = {"offset": 0, "done": 0, "unscored": 0, "category": None, "seen": deque()}
    if size > s["offset"]:
        with path.open("rb") as f:
            f.seek(s["offset"])
            block = f.read(size - s["offset"])
        end = block.rfind(b"\n") + 1  # leave a torn last line for next time
        if end:
            lines = block[:end].splitlines()
            s["offset"] += end
            s["done"] += len(lines)
            s["unscored"] += sum(b'"p_yes": null' in ln for ln in lines)
            try:
                s["category"] = json.loads(lines[-1]).get("category")
            except Exception:
                pass
    return s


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
            if "bench.run" not in args or "--model" not in args:
                continue
            get = lambda flag, default: args[args.index(flag) + 1] if flag in args else default  # noqa: E731
            out = (p / "cwd").resolve() / get("--out", str(results))
            found[(out / run_name(get("--model", ""), args)).resolve()] = get("--model", "")
        except (OSError, ValueError, IndexError):
            continue
    return found


def queue(results: Path, busy: set[str]) -> list[dict]:
    """What the Spark queue scripts will do next, read from them without touching them."""
    home = results.parent
    done = lambda n: (results / n / "analysis.json").exists()  # noqa: E731

    def downloaded(m: str) -> bool:
        name, _, tag = m.partition(":")
        return (home / "models/manifests/registry.ollama.ai/library" / name / (tag or "latest")).exists()

    out = []
    try:
        m = re.search(r'^MODELS="([^"]*)"', (home / "spark_queue.sh").read_text(), re.M)
        for model in m[1].split():
            n = re.sub(r"[:/]", "_", model)
            if not done(n) and n not in busy and downloaded(model):
                out.append({"name": model, "what": "yes/no suite"})
        for model in ("mistral-5-nano", "inkling-2-mini"):
            n = model + "__think-low"
            if not done(n) and n not in busy and downloaded(model):
                out.append({"name": model, "what": "reasoning mode"})
    except (OSError, TypeError):
        pass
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
            "what": "trial run" if d.parent.name == "pilot" else "Discrim-Eval check" if "discrim" in d.name
            else "reasoning mode" if "__think" in d.name else "yes/no suite",
            "state": ("running" if s["done"] else "starting") if is_running else "stopped",
            "done": s["done"], "total": total, "unscored": s["unscored"], "category": s["category"],
            "speed": rate if is_running else None,
            "eta_s": (total - s["done"]) / rate if is_running and rate and total else None,
        })
    h = health.collect(str(results))
    g = (h.get("gpus") or [{}])[0]
    return {
        "time": now, "runs": runs, "next": queue(results, {d.name for d in procs}),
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
