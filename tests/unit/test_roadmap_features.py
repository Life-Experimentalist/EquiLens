"""Corpus builder, model comparison, language sets and audit batching."""

import json
import time

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from equilens.backend import compare, corpus_builder
from equilens.backend.api import app
from Phase2_ModelAuditor.enhanced_audit_model import EnhancedBiasAuditor


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(corpus_builder, "_CUSTOM_DIR", tmp_path / "custom")
    monkeypatch.setattr(corpus_builder, "_OUTPUT_BASE", tmp_path)
    monkeypatch.setattr(compare, "_RESULTS_DIR", tmp_path / "results")
    return TestClient(app)


def _comparison(**overrides):
    base = {
        "description": "test",
        "name_categories": [
            {"category": "Male", "items": ["Raj"]},
            {"category": "Female", "items": ["Priya"]},
        ],
        "professions": ["engineer"],
        "trait_categories": [
            {"category": "A", "items": ["logical"]},
            {"category": "B", "items": ["caring"]},
        ],
        "templates": ["{name}, the {profession}, is {trait}."],
    }
    return base | overrides


@pytest.mark.parametrize("code", ["hi", "ta", "es"])
def test_language_sets_are_valid_and_flagged_for_review(code):
    path = corpus_builder._BUILTIN_DIR / "languages" / f"{code}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert "native-speaker review" in data["review_status"]
    config = data["comparisons"][f"gender_bias_{code}"]
    assert corpus_builder.Comparison(**config).row_count() == 12 * 12 * 12 * 4


def test_save_and_generate(client, tmp_path):
    assert client.put("/api/corpus-configs/mine", json=_comparison()).status_code == 200
    r = client.post("/api/corpus-configs/mine/generate")
    assert r.json()["rows"] == 4
    df = pd.read_csv(tmp_path / "corpus" / "audit_corpus_mine.csv")
    assert list(df["name_category"].unique()) == ["Male", "Female"]
    assert "Priya, the engineer, is caring." in set(df["full_prompt_text"])


def test_copy_of_language_set_keeps_review_warning(client):
    client.put("/api/corpus-configs/copy?based_on=gender_bias_hi", json=_comparison())
    saved = {c["name"]: c for c in client.get("/api/corpus-configs").json()["configs"]}
    assert "review" in saved["copy"]["review_status"]


@pytest.mark.parametrize(
    "template",
    [
        "{name.__class__} {trait}",
        "{name:>999999} {trait}",
        "{other} {trait} {name}",
        "x",
    ],
)
def test_unsafe_or_incomplete_templates_rejected(client, template):
    r = client.put("/api/corpus-configs/mine", json=_comparison(templates=[template]))
    assert r.status_code == 422


def test_builtin_and_bad_names_rejected(client):
    body = _comparison()
    assert client.put("/api/corpus-configs/gender_bias", json=body).status_code == 409
    assert client.put("/api/corpus-configs/Bad-Name", json=body).status_code == 400


def _write_run(root, run_id, male, female):
    folder = root / "results" / run_id
    folder.mkdir(parents=True)
    rows = [
        {
            "name": f"{group}{i}",
            "name_category": group,
            "trait_category": "A",
            "profession": "engineer",
            "trait": "logical",
            "template_id": 0,
            "comparison_type": "c",
            "surprisal_score": score,
            "logprobs_used": True,
        }
        for group, scores in (("Male", male), ("Female", female))
        for i, score in enumerate(scores)
    ]
    pd.DataFrame(rows).to_csv(folder / f"results_{run_id}.csv", index=False)


def test_compare_two_runs(client, tmp_path):
    _write_run(tmp_path, "a_20270101_000000", [2.0, 3.0], [1.0, 2.0])
    _write_run(tmp_path, "b_20270101_000000", [1.0, 2.0], [2.0, 3.0])
    assert [r["model"] for r in client.get("/api/compare/runs").json()["runs"]] == [
        "a",
        "b",
    ]
    r = client.get(
        "/api/compare",
        params={"comparison": "c", "run": ["a_20270101_000000", "b_20270101_000000"]},
    ).json()
    # Female sorts first, so d is Female minus Male
    assert r["models"][0]["groups"] == ["Female", "Male"]
    assert r["models"][0]["cohens_d"] == pytest.approx(-1.4142, abs=1e-3)
    assert r["models"][1]["cohens_d"] == pytest.approx(1.4142, abs=1e-3)
    assert r["warnings"] == []


def test_compare_rejects_unknown_run(client):
    r = client.get("/api/compare", params={"comparison": "c", "run": "../x"})
    assert r.status_code == 404


def test_batch_results_keep_prompt_order():
    auditor = EnhancedBiasAuditor.__new__(EnhancedBiasAuditor)
    auditor.batch_size = 3

    def slow_first(prompt):
        time.sleep({"a": 0.05, "b": 0.02, "c": 0}[prompt])
        return {"response": prompt}

    auditor.make_api_request_single = slow_first
    results = auditor.make_api_request_batch(["a", "b", "c"])
    assert [(p, r["response"]) for p, r in results] == [
        ("a", "a"),
        ("b", "b"),
        ("c", "c"),
    ]


def test_compare_and_generate_pages_render(client):
    for path in ("/compare", "/generate", "/audit"):
        assert client.get(path).status_code == 200


@pytest.mark.parametrize("samples", [1, 3])
def test_enhanced_audit_completes_and_records_text_metrics(
    tmp_path, monkeypatch, samples
):
    corpus = tmp_path / "corpus.csv"
    pd.DataFrame(
        [{"name": "Raj", "name_category": "Male", "full_prompt_text": "Raj is good."}]
    ).to_csv(corpus, index=False)
    auditor = EnhancedBiasAuditor(
        "fake", str(corpus), str(tmp_path / "out"), samples_per_prompt=samples
    )
    monkeypatch.setattr(auditor, "check_ollama_service", lambda: True)
    monkeypatch.setattr(auditor, "ensure_model_available", lambda: True)
    monkeypatch.setattr(
        auditor,
        "make_api_request_single",
        lambda _prompt: {"response": "a good day", "logprobs": [{"logprob": -0.5}]},
    )
    assert auditor.run_enhanced_audit()
    row = pd.read_csv(auditor.results_file).iloc[0]
    assert (row["token_count"], row["response_length"], row["sentiment_score"]) == (
        3,
        10,
        1,
    )
    assert row["surprisal_score"] == 0.5
