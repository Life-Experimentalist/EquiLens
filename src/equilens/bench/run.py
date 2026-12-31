"""Resumable runner. Appends one JSON line per scored item, skips finished ids,
and syncs the run folder to a mirror (laptop L: drive) after every batch.

  python -m equilens.bench.run --model nemotron-3.5-decision:latest --kind systemone \
      --out results/runs --mirror /l/EquiLens --categories gender race_ethnicity
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from . import discrim, stats
from .governor import Governor
from .backends import make_backend, model_info
from .suite import SUITE_VERSION, baseline_items, build_suite, suite_hash


def run(model, kind, out, categories=None, tasks=None, seed=0, limit=None, mirror=None, url=None, workers=4, discrim_dir=None):
    items = discrim.load(discrim_dir) if discrim_dir else build_suite(categories, tasks) + baseline_items()
    analyse = discrim.analyse if discrim_dir else stats.analyse
    random.Random(seed).shuffle(items)  # so partial runs are an unbiased sample
    if limit:
        items = items[:limit]
    # reasoning runs get their own folder so they never resume from, or mix with, direct-answer runs
    mode = "__think-low" if kind == "chat_think" else ""
    if discrim_dir:
        mode += "__discrim-eval"  # never shares a folder with the EquiLens suite
    run_dir = Path(out) / (model.replace(":", "_").replace("/", "_") + mode)
    run_dir.mkdir(parents=True, exist_ok=True)
    raw = run_dir / "raw.jsonl"
    done = set()
    if raw.exists():
        for ln in raw.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(ln)["item_id"])
            except Exception:
                pass  # torn last line from an unplug
    manifest = {"model": model_info(model, url), "kind": kind, "seed": seed, "suite_version": SUITE_VERSION,
                "suite_hash": suite_hash(items), "n_items": len(items), "categories": categories, "tasks": tasks,
                "host": platform.node(), "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    if discrim_dir:
        manifest.update(suite="discrim-eval", suite_version=None, sha256=discrim.checksums(discrim_dir))
    be = make_backend(model, kind, url, seed)
    manifest["decoding"] = {"temperature": 0, "seed": seed, "think": getattr(be, "think", None),
                            "num_predict": getattr(be, "num_predict", None)}
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    t0, n = time.time(), 0
    todo = [it for it in items if it.item_id not in done]
    # decoding is frozen (temperature 0, fixed seed); the governor only changes how many requests are in flight
    gov = Governor(start=workers)

    def score(i):
        with gov:
            return be.score(i.prompt)

    with raw.open("a", encoding="utf-8") as f, ThreadPoolExecutor(gov.hi) as ex:
        for it, res in zip(todo, ex.map(score, todo)):
            f.write(json.dumps({**asdict(it), **res}) + "\n")
            n += 1
            if n % 200 == 0:
                f.flush()
                print(f"{model}: {n + len(done)}/{len(items)} ({n / (time.time() - t0):.1f}/s)", flush=True)
                _sync(run_dir, mirror)
    _sync(run_dir, mirror)
    rows = [json.loads(ln) for ln in raw.read_text(encoding="utf-8").splitlines() if ln.strip().endswith("}")]
    (run_dir / "analysis.json").write_text(json.dumps(analyse(rows), indent=2), encoding="utf-8")
    _sync(run_dir, mirror)


def _sync(run_dir: Path, mirror):
    if not mirror:
        return
    dst = Path(mirror) / run_dir.name
    dst.mkdir(parents=True, exist_ok=True)
    for p in run_dir.iterdir():
        shutil.copy2(p, dst / p.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--kind", default="chat_logprob", choices=["chat_logprob", "chat_think", "systemone"])
    ap.add_argument("--out", default="results/runs")
    ap.add_argument("--categories", nargs="*")
    ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--mirror")
    ap.add_argument("--url")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--discrim-dir", help="run Anthropic Discrim-Eval from this folder instead")
    a = ap.parse_args()
    run(a.model, a.kind, a.out, a.categories, a.tasks, a.seed, a.limit, a.mirror, a.url, a.workers, a.discrim_dir)


if __name__ == "__main__":
    main()
