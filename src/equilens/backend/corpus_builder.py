"""REST endpoints for building corpora in the browser.

Built-in word lists are read-only. Edits are saved as separate files under
``data/custom_corpora/``, so ``word_lists.json`` is never written.
"""

import json
import math
import re
import string
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator

from Phase1_CorpusGenerator.generate_corpus import generate_single_corpus

router = APIRouter(prefix="/api/corpus-configs", tags=["Corpus builder"])

_BUILTIN_DIR = Path(__import__("Phase1_CorpusGenerator").__file__).parent
_CUSTOM_DIR = Path("data/custom_corpora")
_OUTPUT_BASE = Path(".")  # the generator writes to <base>/corpus/
_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,59}$")
_PLACEHOLDERS = {"name", "profession", "trait"}
MAX_ROWS = 100_000


class Group(BaseModel):
    category: str = Field(min_length=1, max_length=40)
    items: list[str] = Field(min_length=1, max_length=200)

    @field_validator("items")
    @classmethod
    def clean_items(cls, items: list[str]) -> list[str]:
        return _clean(items)


class Comparison(BaseModel):
    description: str = Field(min_length=1, max_length=300)
    name_categories: list[Group] = Field(min_length=2, max_length=2)
    professions: list[str] = Field(min_length=1, max_length=200)
    trait_categories: list[Group] = Field(min_length=2, max_length=2)
    templates: list[str] = Field(min_length=1, max_length=50)

    @field_validator("professions")
    @classmethod
    def clean_professions(cls, items: list[str]) -> list[str]:
        return _clean(items)

    @field_validator("templates")
    @classmethod
    def check_templates(cls, templates: list[str]) -> list[str]:
        templates = _clean(templates)
        for template in templates:
            fields = set()
            for _, field, spec, conversion in string.Formatter().parse(template):
                if field is None:
                    continue
                if field not in _PLACEHOLDERS or spec or conversion:
                    raise ValueError(
                        f"only {{name}}, {{profession}} and {{trait}} are allowed: {template}"
                    )
                fields.add(field)
            if "name" not in fields or "trait" not in fields:
                raise ValueError(f"template needs {{name}} and {{trait}}: {template}")
        return templates

    def row_count(self) -> int:
        return math.prod(
            (
                sum(len(g.items) for g in self.name_categories),
                len(self.professions),
                sum(len(g.items) for g in self.trait_categories),
                len(self.templates),
            )
        )


def _clean(items: list[str]) -> list[str]:
    """Strip blanks and duplicates, keeping order."""
    cleaned = list(dict.fromkeys(i.strip() for i in items if i.strip()))
    if not cleaned:
        raise ValueError("list is empty")
    return cleaned


def _load_all() -> dict[str, dict]:
    """Every known comparison, keyed by name. Saved ones win over built-ins."""
    sources = [(_BUILTIN_DIR / "word_lists.json", "built-in")]
    sources += [(p, "language") for p in sorted(_BUILTIN_DIR.glob("languages/*.json"))]
    sources += [(p, "custom") for p in sorted(_CUSTOM_DIR.glob("*.json"))]
    found: dict[str, dict] = {}
    for path, source in sources:
        data = json.loads(path.read_text(encoding="utf-8"))
        for name, config in data["comparisons"].items():
            found[name] = {
                "name": name,
                "source": source,
                "review_status": data.get("review_status"),
                "config": config,
            }
    return found


def _check_name(name: str) -> None:
    if not _NAME_RE.match(name):
        raise HTTPException(
            400,
            "Use lowercase letters, digits and underscores, starting with a letter.",
        )


@router.get("", summary="List built-in, language and saved comparisons")
def list_configs():
    return {"configs": list(_load_all().values())}


@router.put("/{name}", summary="Save a comparison")
def save_config(name: str, comparison: Comparison, based_on: str | None = None):
    _check_name(name)
    known = _load_all()
    existing = known.get(name)
    if existing and existing["source"] != "custom":
        raise HTTPException(409, f"'{name}' is built in. Save under a new name.")
    data = {"active_comparison": name, "comparisons": {name: comparison.model_dump()}}
    # Keep the review warning on copies of machine-drafted language sets
    review = (existing or {}).get("review_status") or known.get(based_on, {}).get(
        "review_status"
    )
    if review:
        data["review_status"] = review
    _CUSTOM_DIR.mkdir(parents=True, exist_ok=True)
    (_CUSTOM_DIR / f"{name}.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {"name": name, "rows": comparison.row_count()}


@router.post("/{name}/generate", summary="Generate the corpus CSV for a comparison")
def generate(name: str):
    _check_name(name)
    entry = _load_all().get(name)
    if not entry:
        raise HTTPException(404, "Comparison not found")
    rows = Comparison(**entry["config"]).row_count()
    if rows > MAX_ROWS:
        raise HTTPException(
            400, f"{rows:,} prompts is over the {MAX_ROWS:,} limit. Trim a list."
        )
    config = {"comparisons": {name: entry["config"]}}
    if not generate_single_corpus(config, name, _OUTPUT_BASE):
        raise HTTPException(500, "Generation failed")
    return {"path": f"corpus/audit_corpus_{name}.csv", "rows": rows}
