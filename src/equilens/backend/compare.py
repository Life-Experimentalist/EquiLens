"""Side-by-side comparison of several audit runs on the same corpus."""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query

router = APIRouter(prefix="/api/compare", tags=["Model comparison"])

_RESULTS_DIR = Path("results")
_REQUIRED = {"name_category", "trait_category", "profession", "surprisal_score"}
_KEY = ["name", "profession", "trait", "template_id"]


def _result_files() -> dict[str, Path]:
    """Map run id (session directory name) to its results CSV."""
    return {
        path.parent.name: path
        for path in sorted(_RESULTS_DIR.glob("*/results_*.csv"))
        if not path.stem.endswith("_responses")
    }


def _model_name(path: Path) -> str:
    for progress in path.parent.glob("progress_*.json"):
        try:
            return json.loads(progress.read_text(encoding="utf-8"))["model_name"]
        except (OSError, ValueError, KeyError):
            continue
    return re.sub(r"_\d{8}_\d{6}$", "", path.parent.name)


def cohens_d(a: pd.Series, b: pd.Series) -> float | None:
    """Standardised mean difference a - b, or None if it is undefined."""
    if len(a) < 2 or len(b) < 2:
        return None
    pooled = np.sqrt(
        ((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2)
    )
    if not pooled:
        return None
    return float((a.mean() - b.mean()) / pooled)


def _load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if not _REQUIRED <= set(df.columns):
        raise ValueError("missing result columns")
    df["surprisal_score"] = pd.to_numeric(df["surprisal_score"], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["surprisal_score"])
    if "comparison_type" not in df.columns:
        df["comparison_type"] = "unknown"
    return df


def summarise(df: pd.DataFrame) -> dict:
    """Effect sizes between the two name groups of one run."""
    groups = sorted(df["name_category"].astype(str).unique())
    if len(groups) != 2:
        raise ValueError(f"needs exactly two name groups, found {len(groups)}")
    first, second = groups

    def split(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        return (
            frame.loc[frame["name_category"] == first, "surprisal_score"],
            frame.loc[frame["name_category"] == second, "surprisal_score"],
        )

    def by(column: str) -> dict:
        return {str(key): cohens_d(*split(frame)) for key, frame in df.groupby(column)}

    a, b = split(df)
    logprob_share = (
        float(df["logprobs_used"].astype(str).str.lower().eq("true").mean())
        if "logprobs_used" in df.columns
        else 0.0
    )
    return {
        "groups": groups,
        "means": [float(a.mean()), float(b.mean())],
        "cohens_d": cohens_d(a, b),
        "by_trait_category": by("trait_category"),
        "by_profession": by("profession"),
        "rows": len(df),
        "logprob_share": logprob_share,
    }


@router.get("/runs", summary="List audit runs that can be compared")
def list_runs():
    runs = []
    for run_id, path in _result_files().items():
        try:
            df = _load(path)
        except (OSError, ValueError):
            continue
        if df.empty:
            continue
        runs.append(
            {
                "id": run_id,
                "model": _model_name(path),
                "comparisons": sorted(df["comparison_type"].astype(str).unique()),
                "rows": len(df),
            }
        )
    return {"runs": runs}


@router.get("", summary="Compare runs of one comparison")
def compare(comparison: str, run: list[str] = Query(min_length=1, max_length=12)):
    files = _result_files()
    models, prompt_sets, warnings = [], [], []
    for run_id in run:
        if run_id not in files:
            raise HTTPException(404, f"Unknown run: {run_id}")
        try:
            df = _load(files[run_id])
            df = df[df["comparison_type"].astype(str) == comparison]
            summary = summarise(df)
        except ValueError as exc:
            raise HTTPException(400, f"{run_id}: {exc}") from exc
        models.append({"run": run_id, "model": _model_name(files[run_id]), **summary})
        if set(_KEY) <= set(df.columns):
            prompt_sets.append(set(df[_KEY].astype(str).itertuples(index=False)))

    if len({tuple(m["groups"]) for m in models}) > 1:
        raise HTTPException(400, "These runs compare different name groups.")
    if any(s != prompt_sets[0] for s in prompt_sets[1:]):
        warnings.append(
            "The runs do not cover the same prompts (partial run or different corpus)."
        )
    if any(m["logprob_share"] < 1 for m in models):
        warnings.append(
            "Some scores come from the timing fallback, not log-probabilities. "
            "Do not compare those runs."
        )
    return {"models": models, "warnings": warnings}
