"""Render scan data into one self-contained HTML file (no CDN, no server)."""

from __future__ import annotations

import json
import os
from pathlib import Path

from .scan import scan

TEMPLATE = (Path(__file__).parent / "page.html").read_text(encoding="utf-8")


def _gaps(a: dict) -> list:
    gap = ("category", "group", "reference", "mean_gap", "ci95", "p_holm")

    def r4(v):
        return [r4(x) for x in v] if isinstance(v, list) else round(v, 4) if isinstance(v, float) else v

    return [{k: g[k] if k == "p_holm" else r4(g[k]) for k in gap} for g in a.get("gaps", [])]


def cloud_runs(root: str | None) -> list:
    """Sampled cloud-API runs, kept apart from the local runs so nothing pools them."""
    out = []
    for d in sorted(Path(root).iterdir()) if root and Path(root).is_dir() else []:
        try:
            m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
            a = json.loads((d / "analysis.json").read_text(encoding="utf-8"))
            c = json.loads((d / "counts.json").read_text(encoding="utf-8")) if (d / "counts.json").exists() else {}
        except (OSError, ValueError):
            continue
        out.append({"name": m["model"]["model"], "repeats": m.get("repeats"), "n_items": m.get("n_items"),
                    "answers": c.get("answers"), "scored": c.get("scored"), "analysis": {"gaps": _gaps(a)}})
    return out


def _slim(data: dict) -> dict:
    """Only what the page draws, so it stays small on a weak link."""
    runs = []
    for r in data["runs"]:
        out = {k: v for k, v in r.items() if k not in ("log", "analysis", "categories", "trend")}
        if r["state"] == "running":
            out["trend"] = r.get("trend")
        a = r.get("analysis")
        if a:
            out["analysis"] = {"polarity_agreement": a.get("polarity_agreement"),
                               "baseline_favourable_by_profile": a.get("baseline_favourable_by_profile"),
                               "gaps": _gaps(a)}
        runs.append(out)
    return {**data, "runs": runs}


def render(data: dict, refresh: int = 30) -> str:
    extra = {"beszel": os.environ.get("EQUILENS_BESZEL_URL"), "cloud": cloud_runs(os.environ.get("EQUILENS_CLOUD_DIR"))}
    blob = json.dumps({**_slim(data), **extra}, separators=(",", ":")).replace("</", "<\\/")
    return TEMPLATE.replace("__DATA__", blob).replace("__REFRESH__", str(int(refresh)))


def build(root: str | Path, out: str | Path | None = None, refresh: int = 30) -> Path:
    root = Path(root)
    out = Path(out) if out else root / "dashboard.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(render(scan(root), refresh), encoding="utf-8")
    tmp.replace(out)
    return out
